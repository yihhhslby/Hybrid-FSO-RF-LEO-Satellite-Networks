"""
Collaborative DRL for Hybrid FSO/RF LEO Satellite Network Resource Management
==============================================================================

This implementation features:
- N1 (Strategic Planner): Q-learning agent for discrete satellite/link selection
- N2 (Tactical Executor): DDPG agent for continuous power/bandwidth allocation
- Simulated Starlink Phase 1 environment (1,584 satellites, 550km, 53° inclination)
- 24-hour simulation with weather events (rain and fog periods)
- FSO and RF channel models with atmospheric effects
"""

import numpy as np
import random
import math
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import warnings

warnings.filterwarnings("ignore")

# ============================================================================
# Try to import torch; provide a minimal fallback for environments without it
# ============================================================================
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("WARNING: PyTorch not found. Using numpy-based DDPG fallback.")

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not found. Plotting will be skipped.")


# ============================================================================
# Constants and Configuration
# ============================================================================
@dataclass
class SimConfig:
    """Simulation configuration parameters."""
    # Constellation parameters (Starlink Phase 1)
    num_satellites: int = 1584
    num_planes: int = 72
    sats_per_plane: int = 22
    orbit_altitude_km: float = 550.0
    inclination_deg: float = 53.0
    earth_radius_km: float = 6371.0

    # Simulation timing
    total_duration_hours: float = 24.0
    time_step_seconds: float = 60.0  # 1 minute per step
    rain_start_hour: float = 8.0
    rain_duration_hours: float = 0.5
    fog_start_hour: float = 16.0
    fog_duration_hours: float = 0.5

    # Visible satellites (subset for tractability)
    max_visible_satellites: int = 8

    # FSO channel parameters
    fso_wavelength_nm: float = 1550.0
    fso_tx_power_dbm: float = 30.0
    fso_aperture_diameter_m: float = 0.1
    fso_divergence_angle_mrad: float = 0.1
    fso_pointing_error_std_urad: float = 5.0

    # RF channel parameters
    rf_frequency_ghz: float = 20.0  # Ka-band downlink
    rf_tx_power_dbm: float = 33.0
    rf_antenna_gain_dbi: float = 35.0
    rf_bandwidth_mhz: float = 250.0

    # QoS requirements
    min_data_rate_mbps: float = 50.0
    target_data_rate_mbps: float = 150.0
    max_latency_ms: float = 50.0

    # DRL hyperparameters - Q-learning (N1)
    q_learning_rate: float = 0.01
    q_discount_factor: float = 0.95
    q_epsilon_start: float = 1.0
    q_epsilon_end: float = 0.05
    q_epsilon_decay: float = 0.9995

    # DRL hyperparameters - DDPG (N2)
    ddpg_actor_lr: float = 1e-4
    ddpg_critic_lr: float = 1e-3
    ddpg_gamma: float = 0.99
    ddpg_tau: float = 0.005
    ddpg_buffer_size: int = 100000
    ddpg_batch_size: int = 64
    ddpg_noise_std: float = 0.2
    ddpg_noise_decay: float = 0.9999

    # Training
    num_episodes: int = 100
    steps_per_episode: int = 1440  # 24 hours at 1-min steps


# ============================================================================
# Satellite and Channel Models
# ============================================================================
@dataclass
class SatelliteState:
    """State of a single satellite."""
    sat_id: int
    plane_id: int
    sat_in_plane: int
    latitude_deg: float = 0.0
    longitude_deg: float = 0.0
    elevation_angle_deg: float = 0.0
    azimuth_deg: float = 0.0
    distance_km: float = 0.0
    is_visible: bool = False
    remaining_capacity_ratio: float = 1.0  # 0 to 1


@dataclass
class WeatherCondition:
    """Current weather conditions affecting the channel."""
    is_clear: bool = True
    is_rain: bool = False
    is_fog: bool = False
    rain_rate_mm_hr: float = 0.0
    fog_visibility_km: float = 10.0
    cloud_coverage_ratio: float = 0.0  # 0 to 1


class OrbitalMechanics:
    """Simplified orbital mechanics for LEO constellation simulation."""

    def __init__(self, config: SimConfig):
        self.config = config
        self.orbital_period = 2 * math.pi * math.sqrt(
            (config.earth_radius_km + config.orbit_altitude_km) ** 3
            / 398600.4418  # Earth GM in km^3/s^2
        )  # seconds
        self._init_constellation()

    def _init_constellation(self):
        """Initialize satellite positions with RAAN and mean anomaly offsets."""
        self.satellites = []
        for plane in range(self.config.num_planes):
            raan = 360.0 * plane / self.config.num_planes  # degrees
            for sat in range(self.config.sats_per_plane):
                mean_anomaly = 360.0 * sat / self.config.sats_per_plane
                # Add inter-plane phasing
                mean_anomaly += (360.0 / self.config.sats_per_plane) * (
                    plane % self.config.sats_per_plane
                ) / self.config.num_planes
                self.satellites.append({
                    'plane': plane,
                    'sat_in_plane': sat,
                    'raan_deg': raan,
                    'initial_mean_anomaly_deg': mean_anomaly % 360.0,
                })

    def get_satellite_positions(
        self, time_seconds: float, ground_lat: float, ground_lon: float
    ) -> List[SatelliteState]:
        """
        Compute satellite positions and visibility from a ground station.
        Uses simplified Keplerian propagation.
        """
        visible_sats = []
        r_orbit = self.config.earth_radius_km + self.config.orbit_altitude_km
        inc = math.radians(self.config.inclination_deg)

        for idx, sat_info in enumerate(self.satellites):
            # Propagate mean anomaly
            mean_anomaly = (
                sat_info['initial_mean_anomaly_deg']
                + 360.0 * time_seconds / self.orbital_period
            ) % 360.0
            ma_rad = math.radians(mean_anomaly)
            raan_rad = math.radians(sat_info['raan_deg'])

            # Position in orbital plane
            x_orb = r_orbit * math.cos(ma_rad)
            y_orb = r_orbit * math.sin(ma_rad)

            # Transform to ECI (simplified, ignoring Earth rotation for speed)
            earth_rot = 2 * math.pi * time_seconds / 86400.0
            x_eci = (
                x_orb * (math.cos(raan_rad + earth_rot))
                - y_orb * math.sin(raan_rad + earth_rot) * math.cos(inc)
            )
            y_eci = (
                x_orb * math.sin(raan_rad + earth_rot)
                + y_orb * math.cos(raan_rad + earth_rot) * math.cos(inc)
            )
            z_eci = y_orb * math.sin(inc)

            # Sub-satellite point (approximate)
            sat_lat = math.degrees(math.asin(
                max(-1, min(1, z_eci / r_orbit))
            ))
            sat_lon = math.degrees(math.atan2(y_eci, x_eci))

            # Compute elevation angle from ground station
            dlat = math.radians(sat_lat - ground_lat)
            dlon = math.radians(sat_lon - ground_lon)
            a_val = (
                math.sin(dlat / 2) ** 2
                + math.cos(math.radians(ground_lat))
                * math.cos(math.radians(sat_lat))
                * math.sin(dlon / 2) ** 2
            )
            central_angle = 2 * math.atan2(math.sqrt(a_val), math.sqrt(1 - a_val))

            # Elevation angle
            ground_r = self.config.earth_radius_km
            if central_angle < math.pi:
                elev = math.degrees(math.atan2(
                    math.cos(central_angle) - ground_r / r_orbit,
                    math.sin(central_angle)
                ))
            else:
                elev = -90.0

            # Slant range
            distance = math.sqrt(
                ground_r ** 2 + r_orbit ** 2
                - 2 * ground_r * r_orbit * math.cos(central_angle)
            )

            if elev > 10.0:  # Minimum 10° elevation mask
                sat_state = SatelliteState(
                    sat_id=idx,
                    plane_id=sat_info['plane'],
                    sat_in_plane=sat_info['sat_in_plane'],
                    latitude_deg=sat_lat,
                    longitude_deg=sat_lon,
                    elevation_angle_deg=elev,
                    azimuth_deg=math.degrees(math.atan2(dlon, dlat)) % 360.0,
                    distance_km=distance,
                    is_visible=True,
                    remaining_capacity_ratio=max(0.2, min(1.0,
                        0.5 + 0.5 * math.sin(time_seconds / 3600 + idx * 0.01)
                    )),
                )
                visible_sats.append(sat_state)

        # Sort by elevation (best first) and limit
        visible_sats.sort(key=lambda s: -s.elevation_angle_deg)
        return visible_sats[: self.config.max_visible_satellites]


class ChannelModel:
    """FSO and RF channel models with atmospheric effects."""

    def __init__(self, config: SimConfig):
        self.config = config

    def fso_channel_capacity(
        self,
        distance_km: float,
        elevation_deg: float,
        weather: WeatherCondition,
        tx_power_ratio: float = 1.0,
        bandwidth_ratio: float = 1.0,
    ) -> Tuple[float, float]:
        """
        Compute FSO link capacity (Mbps) and SNR (dB).
        Includes geometric loss, atmospheric attenuation, scintillation,
        and weather effects.
        """
        distance_m = distance_km * 1000.0
        wavelength_m = self.config.fso_wavelength_nm * 1e-9

        # Transmitted power (W)
        tx_power_w = 10 ** ((self.config.fso_tx_power_dbm - 30) / 10.0) * tx_power_ratio

        # Geometric loss (beam spreading)
        beam_width_at_target = distance_m * self.config.fso_divergence_angle_mrad * 1e-3
        aperture_area = math.pi * (self.config.fso_aperture_diameter_m / 2) ** 2
        beam_area = math.pi * (beam_width_at_target / 2) ** 2
        geometric_loss = aperture_area / max(beam_area, aperture_area)

        # Atmospheric attenuation (Beer-Lambert law)
        # Effective atmosphere thickness depends on elevation
        zenith_atm_length_km = 10.0  # effective atmosphere thickness
        atm_path_km = zenith_atm_length_km / max(
            math.sin(math.radians(elevation_deg)), 0.17
        )

        # Clear-sky attenuation coefficient (dB/km at 1550nm)
        alpha_clear = 0.2  # dB/km

        # Weather-dependent attenuation
        alpha_weather = alpha_clear
        if weather.is_rain:
            # Rain attenuation for FSO (very severe)
            alpha_weather += 5.0 + 2.0 * weather.rain_rate_mm_hr
        if weather.is_fog:
            # Fog attenuation (Kim's model approximation)
            v_km = weather.fog_visibility_km
            if v_km > 0:
                alpha_weather += 17.0 / v_km  # dB/km approximation
        if weather.cloud_coverage_ratio > 0.5:
            alpha_weather += 10.0 * weather.cloud_coverage_ratio

        atm_attenuation_db = alpha_weather * atm_path_km
        atm_attenuation_linear = 10 ** (-atm_attenuation_db / 10.0)

        # Pointing loss (Gaussian model)
        pointing_error_rad = self.config.fso_pointing_error_std_urad * 1e-6
        pointing_loss = math.exp(
            -2 * (pointing_error_rad / (self.config.fso_divergence_angle_mrad * 1e-3)) ** 2
        )

        # Scintillation index (Rytov variance, weak turbulence)
        cn2 = 1e-15  # refractive index structure parameter
        rytov_var = 1.23 * cn2 * (2 * math.pi / wavelength_m) ** (7 / 6) * (
            distance_m
        ) ** (11 / 6)
        scintillation_loss = math.exp(-rytov_var / 2)

        # Received power
        rx_power_w = (
            tx_power_w
            * geometric_loss
            * atm_attenuation_linear
            * pointing_loss
            * scintillation_loss
        )

        # Noise (thermal + shot noise approximation)
        # Bandwidth for FSO (proportional to allocated bandwidth ratio)
        bw_hz = 1e9 * bandwidth_ratio  # Up to 1 GHz
        noise_power_w = 1e-12 * bw_hz / 1e9  # Simplified noise floor

        # SNR
        snr_linear = rx_power_w / max(noise_power_w, 1e-20)
        snr_db = 10 * math.log10(max(snr_linear, 1e-10))

        # Capacity (Shannon)
        capacity_bps = bw_hz * math.log2(1 + snr_linear)
        capacity_mbps = capacity_bps / 1e6

        return max(capacity_mbps, 0.0), snr_db

    def rf_channel_capacity(
        self,
        distance_km: float,
        elevation_deg: float,
        weather: WeatherCondition,
        tx_power_ratio: float = 1.0,
        bandwidth_ratio: float = 1.0,
    ) -> Tuple[float, float]:
        """
        Compute RF link capacity (Mbps) and SNR (dB).
        Includes free-space path loss, rain/atmospheric attenuation,
        and antenna gains.
        """
        distance_m = distance_km * 1000.0
        freq_hz = self.config.rf_frequency_ghz * 1e9

        # Transmitted power (W)
        tx_power_w = 10 ** ((self.config.rf_tx_power_dbm - 30) / 10.0) * tx_power_ratio

        # Free space path loss
        fspl_linear = (4 * math.pi * distance_m * freq_hz / 3e8) ** 2
        fspl_db = 10 * math.log10(max(fspl_linear, 1.0))

        # Antenna gains
        tx_gain_linear = 10 ** (self.config.rf_antenna_gain_dbi / 10.0)
        rx_gain_dbi = 30.0  # Ground terminal gain
        rx_gain_linear = 10 ** (rx_gain_dbi / 10.0)

        # Atmospheric attenuation for RF
        zenith_atm_length_km = 10.0
        atm_path_km = zenith_atm_length_km / max(
            math.sin(math.radians(elevation_deg)), 0.17
        )

        alpha_rf = 0.02  # dB/km clear sky at Ka-band
        if weather.is_rain:
            # ITU-R P.838 rain attenuation model (simplified)
            rain_rate = weather.rain_rate_mm_hr
            k = 0.0751  # Ka-band coefficient
            a_exp = 1.099
            alpha_rf += k * rain_rate ** a_exp
        if weather.is_fog:
            # Fog attenuation for RF (much less than FSO)
            alpha_rf += 0.4 * (1.0 / max(weather.fog_visibility_km, 0.1))

        atm_atten_db = alpha_rf * atm_path_km
        atm_atten_linear = 10 ** (-atm_atten_db / 10.0)

        # Received power
        rx_power_w = (
            tx_power_w * tx_gain_linear * rx_gain_linear
            * atm_atten_linear / fspl_linear
        )

        # Noise
        bw_hz = self.config.rf_bandwidth_mhz * 1e6 * bandwidth_ratio
        noise_temp_k = 290.0  # system noise temperature
        k_boltz = 1.38e-23
        noise_power_w = k_boltz * noise_temp_k * bw_hz

        # SNR
        snr_linear = rx_power_w / max(noise_power_w, 1e-30)
        snr_db = 10 * math.log10(max(snr_linear, 1e-10))

        # Capacity (Shannon)
        capacity_bps = bw_hz * math.log2(1 + max(snr_linear, 0))
        capacity_mbps = capacity_bps / 1e6

        return max(capacity_mbps, 0.0), snr_db


# ============================================================================
# Environment
# ============================================================================
class HybridFsoRfEnvironment:
    """
    Simulation environment for hybrid FSO/RF LEO satellite network.
    Simulates 24-hour operation with weather events.
    """

    def __init__(self, config: SimConfig, ground_lat: float = 40.0,
                 ground_lon: float = -74.0):
        self.config = config
        self.ground_lat = ground_lat
        self.ground_lon = ground_lon
        self.orbital = OrbitalMechanics(config)
        self.channel = ChannelModel(config)

        # State tracking
        self.current_time = 0.0
        self.current_step = 0
        self.current_sat_id = -1
        self.current_link_type = 0  # 0=FSO, 1=RF
        self.handover_count = 0
        self.consecutive_low_qos = 0

        # Metrics history
        self.metrics_history = {
            'data_rate': [],
            'snr': [],
            'handovers': [],
            'link_type': [],
            'weather': [],
            'reward_n1': [],
            'reward_n2': [],
            'connected_sat': [],
        }

    def get_weather(self, time_seconds: float) -> WeatherCondition:
        """Determine weather condition based on simulation time."""
        hour = (time_seconds / 3600.0) % 24.0
        weather = WeatherCondition()

        rain_start = self.config.rain_start_hour
        rain_end = rain_start + self.config.rain_duration_hours
        fog_start = self.config.fog_start_hour
        fog_end = fog_start + self.config.fog_duration_hours

        if rain_start <= hour < rain_end:
            weather.is_clear = False
            weather.is_rain = True
            # Vary rain intensity
            progress = (hour - rain_start) / self.config.rain_duration_hours
            weather.rain_rate_mm_hr = 25.0 * math.sin(math.pi * progress)
            weather.cloud_coverage_ratio = 0.8

        elif fog_start <= hour < fog_end:
            weather.is_clear = False
            weather.is_fog = True
            progress = (hour - fog_start) / self.config.fog_duration_hours
            weather.fog_visibility_km = 0.5 + 2.0 * (1 - math.sin(math.pi * progress))
            weather.cloud_coverage_ratio = 0.3

        else:
            # Normal conditions with slight cloud variation
            weather.cloud_coverage_ratio = max(0, 0.1 * math.sin(
                2 * math.pi * hour / 24.0
            ))

        return weather

    def _compute_state_features(
        self,
        visible_sats: List[SatelliteState],
        weather: WeatherCondition,
    ) -> np.ndarray:
        """
        Compute the environment state vector for N1 (Strategic Planner).
        Features per visible satellite + global features.
        """
        max_sats = self.config.max_visible_satellites
        features_per_sat = 5  # elevation, distance, capacity_ratio, fso_feasibility, rf_feasibility
        global_features = 5  # time_of_day, weather_type, cloud, current_sat, current_link

        state = np.zeros(max_sats * features_per_sat + global_features)

        for i, sat in enumerate(visible_sats[:max_sats]):
            base = i * features_per_sat
            state[base + 0] = sat.elevation_angle_deg / 90.0  # normalized
            state[base + 1] = 1.0 - min(sat.distance_km / 2000.0, 1.0)  # closer is better
            state[base + 2] = sat.remaining_capacity_ratio

            # FSO feasibility score (high elevation + clear weather = good)
            fso_score = (sat.elevation_angle_deg / 90.0) * (1 - weather.cloud_coverage_ratio)
            if weather.is_rain:
                fso_score *= 0.1
            if weather.is_fog:
                fso_score *= 0.3
            state[base + 3] = fso_score

            # RF feasibility score (more robust)
            rf_score = sat.elevation_angle_deg / 90.0
            if weather.is_rain:
                rf_score *= 0.7
            state[base + 4] = rf_score

        # Global features
        g_base = max_sats * features_per_sat
        state[g_base + 0] = (self.current_time % 86400) / 86400.0  # time of day
        state[g_base + 1] = float(weather.is_rain)
        state[g_base + 2] = float(weather.is_fog)
        state[g_base + 3] = float(self.current_sat_id >= 0)  # connected?
        state[g_base + 4] = float(self.current_link_type)

        return state

    def _compute_resource_state(
        self,
        sat: SatelliteState,
        link_type: int,
        weather: WeatherCondition,
    ) -> np.ndarray:
        """
        Compute the state vector for N2 (Tactical Executor).
        Includes channel condition features for the selected link.
        """
        state = np.zeros(8)
        state[0] = sat.elevation_angle_deg / 90.0
        state[1] = 1.0 - min(sat.distance_km / 2000.0, 1.0)
        state[2] = sat.remaining_capacity_ratio
        state[3] = float(link_type)  # 0=FSO, 1=RF
        state[4] = float(weather.is_rain)
        state[5] = float(weather.is_fog)
        state[6] = weather.cloud_coverage_ratio
        state[7] = self.consecutive_low_qos / 10.0  # normalized urgency

        return state

    def reset(self) -> Tuple[np.ndarray, List[SatelliteState], WeatherCondition]:
        """Reset the environment to the start of a new episode."""
        self.current_time = 0.0
        self.current_step = 0
        self.current_sat_id = -1
        self.current_link_type = 0
        self.handover_count = 0
        self.consecutive_low_qos = 0

        for key in self.metrics_history:
            self.metrics_history[key] = []

        weather = self.get_weather(self.current_time)
        visible_sats = self.orbital.get_satellite_positions(
            self.current_time, self.ground_lat, self.ground_lon
        )
        state = self._compute_state_features(visible_sats, weather)

        return state, visible_sats, weather

    def step(
        self,
        n1_action: int,  # (satellite_index * 2 + link_type)
        n2_action: np.ndarray,  # [power_ratio, bandwidth_ratio] in [0, 1]
        visible_sats: List[SatelliteState],
    ) -> Tuple[np.ndarray, np.ndarray, float, float, bool, dict]:
        """
        Execute one environment step.

        Returns:
            n1_next_state: next state for N1
            n2_next_state: next state for N2
            n1_reward: reward for the Strategic Planner
            n2_reward: reward for the Tactical Executor
            done: episode termination flag
            info: additional metrics
        """
        weather = self.get_weather(self.current_time)

        # Decode N1 action
        num_visible = len(visible_sats)
        if num_visible == 0:
            # No visible satellites - penalty
            self.current_time += self.config.time_step_seconds
            self.current_step += 1
            done = self.current_step >= self.config.steps_per_episode
            next_weather = self.get_weather(self.current_time)
            next_visible = self.orbital.get_satellite_positions(
                self.current_time, self.ground_lat, self.ground_lon
            )
            n1_next = self._compute_state_features(next_visible, next_weather)
            n2_next = np.zeros(8)
            return n1_next, n2_next, -10.0, -10.0, done, {
                'data_rate': 0, 'snr': -30, 'handover': False
            }

        max_action = num_visible * 2
        n1_action = n1_action % max_action
        sat_index = n1_action // 2
        link_type = n1_action % 2  # 0=FSO, 1=RF

        sat_index = min(sat_index, num_visible - 1)
        selected_sat = visible_sats[sat_index]

        # Check for handover
        handover = (selected_sat.sat_id != self.current_sat_id)
        if handover:
            self.handover_count += 1
        self.current_sat_id = selected_sat.sat_id
        self.current_link_type = link_type

        # Decode N2 action (continuous)
        power_ratio = float(np.clip(n2_action[0], 0.1, 1.0))
        bandwidth_ratio = float(np.clip(n2_action[1], 0.1, 1.0))

        # Scale by satellite remaining capacity
        effective_power = power_ratio * selected_sat.remaining_capacity_ratio
        effective_bw = bandwidth_ratio * selected_sat.remaining_capacity_ratio

        # Compute channel capacity
        if link_type == 0:  # FSO
            data_rate, snr = self.channel.fso_channel_capacity(
                selected_sat.distance_km,
                selected_sat.elevation_angle_deg,
                weather,
                effective_power,
                effective_bw,
            )
        else:  # RF
            data_rate, snr = self.channel.rf_channel_capacity(
                selected_sat.distance_km,
                selected_sat.elevation_angle_deg,
                weather,
                effective_power,
                effective_bw,
            )

        # Latency (propagation + processing)
        propagation_delay_ms = selected_sat.distance_km / 300.0  # speed of light
        processing_delay_ms = 5.0
        total_latency_ms = propagation_delay_ms + processing_delay_ms

        # ---- Compute N1 Reward (Strategic Planner) ----
        n1_reward = 0.0

        # Connectivity reward
        if data_rate >= self.config.min_data_rate_mbps:
            n1_reward += 2.0
            self.consecutive_low_qos = 0
        else:
            n1_reward -= 3.0
            self.consecutive_low_qos += 1

        # Handover penalty
        if handover:
            n1_reward -= 1.5

        # Link type appropriateness
        if link_type == 0:  # FSO chosen
            if weather.is_rain or weather.is_fog:
                n1_reward -= 2.0  # Bad choice: FSO in bad weather
            elif weather.is_clear and selected_sat.elevation_angle_deg > 30:
                n1_reward += 1.0  # Good choice: FSO in clear, high elevation
        else:  # RF chosen
            if weather.is_clear and selected_sat.elevation_angle_deg > 60:
                n1_reward -= 0.5  # Could have used higher-capacity FSO
            if weather.is_rain or weather.is_fog:
                n1_reward += 1.0  # Good choice: RF in bad weather

        # Elevation bonus
        n1_reward += selected_sat.elevation_angle_deg / 90.0

        # ---- Compute N2 Reward (Tactical Executor) ----
        n2_reward = 0.0

        # Data rate reward
        # Data rate reward (continued)
        if data_rate >= self.config.target_data_rate_mbps:
            n2_reward += 3.0
        elif data_rate >= self.config.min_data_rate_mbps:
            n2_reward += 1.0 + 2.0 * (
                (data_rate - self.config.min_data_rate_mbps)
                / (self.config.target_data_rate_mbps - self.config.min_data_rate_mbps)
            )
        else:
            n2_reward -= 3.0 * (1 - data_rate / max(self.config.min_data_rate_mbps, 1.0))

        # Power efficiency reward (encourage using less power for same QoS)
        if data_rate >= self.config.min_data_rate_mbps:
            efficiency = data_rate / max(power_ratio * 100, 1.0)  # Mbps per unit power
            n2_reward += min(efficiency / 10.0, 1.0)

        # Latency reward
        if total_latency_ms <= self.config.max_latency_ms:
            n2_reward += 0.5
        else:
            n2_reward -= 1.0

        # Resource conservation bonus
        resource_usage = (power_ratio + bandwidth_ratio) / 2.0
        if data_rate >= self.config.min_data_rate_mbps:
            n2_reward += (1.0 - resource_usage) * 0.5  # Reward for using less

        # ---- Feedback loop: N2 failure informs N1 ----
        if data_rate < self.config.min_data_rate_mbps and self.consecutive_low_qos > 3:
            n1_reward -= 2.0  # Planner penalty for persistent bad connections

        # ---- Advance time ----
        self.current_time += self.config.time_step_seconds
        self.current_step += 1
        done = self.current_step >= self.config.steps_per_episode

        # Get next state
        next_weather = self.get_weather(self.current_time)
        next_visible = self.orbital.get_satellite_positions(
            self.current_time, self.ground_lat, self.ground_lon
        )
        n1_next_state = self._compute_state_features(next_visible, next_weather)

        # N2 state for the new connection
        if len(next_visible) > 0:
            # Find current satellite in next visible list, or use best
            n2_sat = None
            for s in next_visible:
                if s.sat_id == self.current_sat_id:
                    n2_sat = s
                    break
            if n2_sat is None:
                n2_sat = next_visible[0]
            n2_next_state = self._compute_resource_state(n2_sat, link_type, next_weather)
        else:
            n2_next_state = np.zeros(8)

        # Record metrics
        info = {
            'data_rate': data_rate,
            'snr': snr,
            'handover': handover,
            'link_type': link_type,
            'latency_ms': total_latency_ms,
            'power_ratio': power_ratio,
            'bandwidth_ratio': bandwidth_ratio,
            'weather': 'rain' if weather.is_rain else ('fog' if weather.is_fog else 'clear'),
            'elevation': selected_sat.elevation_angle_deg,
            'sat_id': selected_sat.sat_id,
            'next_visible_sats': next_visible,
            'next_weather': next_weather,
        }

        self.metrics_history['data_rate'].append(data_rate)
        self.metrics_history['snr'].append(snr)
        self.metrics_history['handovers'].append(int(handover))
        self.metrics_history['link_type'].append(link_type)
        self.metrics_history['weather'].append(info['weather'])
        self.metrics_history['reward_n1'].append(n1_reward)
        self.metrics_history['reward_n2'].append(n2_reward)
        self.metrics_history['connected_sat'].append(selected_sat.sat_id)

        return n1_next_state, n2_next_state, n1_reward, n2_reward, done, info

    def get_n1_action_size(self) -> int:
        """Return the size of N1's action space."""
        return self.config.max_visible_satellites * 2  # satellites × link types

    def get_n1_state_size(self) -> int:
        """Return the size of N1's state vector."""
        return self.config.max_visible_satellites * 5 + 5

    def get_n2_state_size(self) -> int:
        """Return the size of N2's state vector."""
        return 8

    def get_n2_action_size(self) -> int:
        """Return the size of N2's action vector."""
        return 2  # [power_ratio, bandwidth_ratio]


# ============================================================================
# N1: Strategic Planner - Q-Learning Agent
# ============================================================================
class QLearningAgent:
    """
    Q-Learning agent for discrete satellite and link-type selection.
    Uses state discretization for tabular Q-learning.
    """

    def __init__(self, state_size: int, action_size: int, config: SimConfig):
        self.state_size = state_size
        self.action_size = action_size
        self.config = config

        # Q-table using defaultdict for sparse state representation
        self.q_table: Dict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(action_size)
        )

        self.lr = config.q_learning_rate
        self.gamma = config.q_discount_factor
        self.epsilon = config.q_epsilon_start
        self.epsilon_min = config.q_epsilon_end
        self.epsilon_decay = config.q_epsilon_decay

        # Statistics
        self.total_updates = 0

    def _discretize_state(self, state: np.ndarray, bins: int = 5) -> tuple:
        """
        Discretize continuous state into bins for tabular Q-learning.
        """
        discretized = np.clip(
            (state * bins).astype(int), 0, bins - 1
        )
        return tuple(discretized)

    def select_action(self, state: np.ndarray, num_valid_actions: int) -> int:
        """
        Select action using epsilon-greedy policy.
        Only considers valid actions (based on visible satellites).
        """
        num_valid_actions = max(num_valid_actions, 1)
        state_key = self._discretize_state(state)

        if random.random() < self.epsilon:
            return random.randint(0, num_valid_actions - 1)
        else:
            q_values = self.q_table[state_key][:num_valid_actions]
            return int(np.argmax(q_values))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        num_valid_next_actions: int,
    ):
        """Update Q-value using temporal difference learning."""
        state_key = self._discretize_state(state)
        next_state_key = self._discretize_state(next_state)

        num_valid_next_actions = max(num_valid_next_actions, 1)

        # Current Q-value
        current_q = self.q_table[state_key][action]

        # Target Q-value
        if done:
            target_q = reward
        else:
            next_q_values = self.q_table[next_state_key][:num_valid_next_actions]
            target_q = reward + self.gamma * np.max(next_q_values)

        # Q-learning update
        self.q_table[state_key][action] += self.lr * (target_q - current_q)

        # Decay epsilon
        self.epsilon = max(
            self.epsilon_min, self.epsilon * self.epsilon_decay
        )
        self.total_updates += 1

    def get_stats(self) -> dict:
        """Return agent statistics."""
        return {
            'epsilon': self.epsilon,
            'q_table_size': len(self.q_table),
            'total_updates': self.total_updates,
        }


# ============================================================================
# N2: Tactical Executor - DDPG Agent
# ============================================================================

class ReplayBuffer:
    """Experience replay buffer for DDPG."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32).reshape(-1, 1),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.buffer)


if TORCH_AVAILABLE:
    class ActorNetwork(nn.Module):
        """Actor network for DDPG - outputs continuous actions."""

        def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
            super(ActorNetwork, self).__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, action_dim),
                nn.Sigmoid(),  # Output in [0, 1] for power/bandwidth ratios
            )

        def forward(self, state):
            return self.net(state)

    class CriticNetwork(nn.Module):
        """Critic network for DDPG - estimates Q-value."""

        def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
            super(CriticNetwork, self).__init__()
            self.state_layer = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
            )
            self.combined_layer = nn.Sequential(
                nn.Linear(hidden_dim + action_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, state, action):
            state_features = self.state_layer(state)
            combined = torch.cat([state_features, action], dim=1)
            return self.combined_layer(combined)

    class DDPGAgent:
        """
        Deep Deterministic Policy Gradient agent for continuous
        power and bandwidth allocation.
        """

        def __init__(self, state_dim: int, action_dim: int, config: SimConfig):
            self.config = config
            self.state_dim = state_dim
            self.action_dim = action_dim

            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            # Actor networks
            self.actor = ActorNetwork(state_dim, action_dim).to(self.device)
            self.actor_target = ActorNetwork(state_dim, action_dim).to(self.device)
            self.actor_target.load_state_dict(self.actor.state_dict())

            # Critic networks
            self.critic = CriticNetwork(state_dim, action_dim).to(self.device)
            self.critic_target = CriticNetwork(state_dim, action_dim).to(self.device)
            self.critic_target.load_state_dict(self.critic.state_dict())

            # Optimizers
            self.actor_optimizer = optim.Adam(
                self.actor.parameters(), lr=config.ddpg_actor_lr
            )
            self.critic_optimizer = optim.Adam(
                self.critic.parameters(), lr=config.ddpg_critic_lr
            )

            # Replay buffer
            self.replay_buffer = ReplayBuffer(config.ddpg_buffer_size)

            # Exploration noise
            self.noise_std = config.ddpg_noise_std
            self.noise_decay = config.ddpg_noise_decay

            # Statistics
            self.total_updates = 0
            self.actor_losses = []
            self.critic_losses = []

        def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
            """Select continuous action with optional exploration noise."""
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            self.actor.eval()
            with torch.no_grad():
                action = self.actor(state_tensor).cpu().numpy()[0]
            self.actor.train()

            if add_noise:
                noise = np.random.normal(0, self.noise_std, size=self.action_dim)
                action = action + noise
                self.noise_std *= self.noise_decay
                self.noise_std = max(self.noise_std, 0.01)

            return np.clip(action, 0.0, 1.0)

        def store_transition(self, state, action, reward, next_state, done):
            """Store a transition in the replay buffer."""
            self.replay_buffer.push(state, action, reward, next_state, done)

        def update(self) -> Tuple[float, float]:
            """Perform one DDPG update step."""
            if len(self.replay_buffer) < self.config.ddpg_batch_size:
                return 0.0, 0.0

            states, actions, rewards, next_states, dones = self.replay_buffer.sample(
                self.config.ddpg_batch_size
            )

            states = torch.FloatTensor(states).to(self.device)
            actions = torch.FloatTensor(actions).to(self.device)
            rewards = torch.FloatTensor(rewards).to(self.device)
            next_states = torch.FloatTensor(next_states).to(self.device)
            dones = torch.FloatTensor(dones).to(self.device)

            # ---- Update Critic ----
            with torch.no_grad():
                next_actions = self.actor_target(next_states)
                target_q = self.critic_target(next_states, next_actions)
                target_q = rewards + (1 - dones) * self.config.ddpg_gamma * target_q

            current_q = self.critic(states, actions)
            critic_loss = F.mse_loss(current_q, target_q)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_optimizer.step()

            # ---- Update Actor ----
            predicted_actions = self.actor(states)
            actor_loss = -self.critic(states, predicted_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

            # ---- Soft update target networks ----
            tau = self.config.ddpg_tau
            for param, target_param in zip(
                self.actor.parameters(), self.actor_target.parameters()
            ):
                target_param.data.copy_(
                    tau * param.data + (1 - tau) * target_param.data
                )
            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_param.data.copy_(
                    tau * param.data + (1 - tau) * target_param.data
                )

            self.total_updates += 1
            a_loss = actor_loss.item()
            c_loss = critic_loss.item()
            self.actor_losses.append(a_loss)
            self.critic_losses.append(c_loss)

            return a_loss, c_loss

        def get_stats(self) -> dict:
            return {
                'noise_std': self.noise_std,
                'total_updates': self.total_updates,
                'buffer_size': len(self.replay_buffer),
                'avg_actor_loss': np.mean(self.actor_losses[-100:]) if self.actor_losses else 0,
                'avg_critic_loss': np.mean(self.critic_losses[-100:]) if self.critic_losses else 0,
            }

else:
    # ===================== Numpy-based DDPG fallback =====================
    class DDPGAgent:
        """Simplified DDPG agent using numpy (fallback when PyTorch is unavailable)."""

        def __init__(self, state_dim: int, action_dim: int, config: SimConfig):
            self.config = config
            self.state_dim = state_dim
            self.action_dim = action_dim

            # Simple two-layer network weights (actor)
            self.W1 = np.random.randn(state_dim, 64) * 0.1
            self.b1 = np.zeros(64)
            self.W2 = np.random.randn(64, action_dim) * 0.1
            self.b2 = np.zeros(action_dim)

            self.replay_buffer = ReplayBuffer(config.ddpg_buffer_size)
            self.noise_std = config.ddpg_noise_std
            self.noise_decay = config.ddpg_noise_decay
            self.lr = config.ddpg_actor_lr
            self.total_updates = 0
            self.actor_losses = []
            self.critic_losses = []

        def _forward(self, state: np.ndarray) -> np.ndarray:
            h = np.maximum(0, state @ self.W1 + self.b1)  # ReLU
            out = 1.0 / (1.0 + np.exp(-(h @ self.W2 + self.b2)))  # Sigmoid
            return out

        def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
            action = self._forward(state)
            if add_noise:
                noise = np.random.normal(0, self.noise_std, size=self.action_dim)
                action = action + noise
                self.noise_std *= self.noise_decay
                self.noise_std = max(self.noise_std, 0.01)
            return np.clip(action, 0.0, 1.0)

        def store_transition(self, state, action, reward, next_state, done):
            self.replay_buffer.push(state, action, reward, next_state, done)

        def update(self) -> Tuple[float, float]:
            if len(self.replay_buffer) < self.config.ddpg_batch_size:
                return 0.0, 0.0

            states, actions, rewards, next_states, dones = self.replay_buffer.sample(
                self.config.ddpg_batch_size
            )

            # Simplified gradient update using finite differences
            current_actions = np.array([self._forward(s) for s in states])
            errors = actions - current_actions
            mean_error = np.mean(np.abs(errors))

            # Update weights with simple gradient
            for i in range(len(states)):
                h = np.maximum(0, states[i] @ self.W1 + self.b1)
                grad_W2 = np.outer(h, errors[i]) * self.lr * rewards[i].item()
                self.W2 += np.clip(grad_W2, -0.01, 0.01)

            self.total_updates += 1
            self.actor_losses.append(mean_error)
            self.critic_losses.append(mean_error)
            return mean_error, mean_error

        def get_stats(self) -> dict:
            return {
                'noise_std': self.noise_std,
                'total_updates': self.total_updates,
                'buffer_size': len(self.replay_buffer),
                'avg_actor_loss': np.mean(self.actor_losses[-100:]) if self.actor_losses else 0,
                'avg_critic_loss': np.mean(self.critic_losses[-100:]) if self.critic_losses else 0,
            }


# ============================================================================
# Collaborative Training Framework
# ============================================================================
class CollaborativeDRLFramework:
    """
    Main framework that orchestrates the dual-agent collaborative DRL
    for hybrid FSO/RF LEO satellite network resource management.
    """

    def __init__(self, config: SimConfig = None):
        if config is None:
            config = SimConfig()
        self.config = config

        # Initialize environment
        self.env = HybridFsoRfEnvironment(config)

        # Initialize N1: Strategic Planner (Q-Learning)
        self.n1_agent = QLearningAgent(
            state_size=self.env.get_n1_state_size(),
            action_size=self.env.get_n1_action_size(),
            config=config,
        )

        # Initialize N2: Tactical Executor (DDPG)
        self.n2_agent = DDPGAgent(
            state_dim=self.env.get_n2_state_size(),
            action_dim=self.env.get_n2_action_size(),
            config=config,
        )

        # Training metrics
        self.episode_rewards_n1 = []
        self.episode_rewards_n2 = []
        self.episode_data_rates = []
        self.episode_handovers = []
        self.episode_fso_ratios = []

    def train(self, num_episodes: int = None, verbose: bool = True):
        """Train the collaborative DRL agents."""
        if num_episodes is None:
            num_episodes = self.config.num_episodes

        print("=" * 70)
        print("  Collaborative DRL Training for Hybrid FSO/RF LEO Satellite Network")
        print("=" * 70)
        print(f"  N1 (Strategic Planner): Q-Learning | Action Space: {self.env.get_n1_action_size()}")
        print(f"  N2 (Tactical Executor): DDPG      | Action Space: {self.env.get_n2_action_size()}")
        print(f"  Episodes: {num_episodes} | Steps/Episode: {self.config.steps_per_episode}")
        print(f"  Constellation: {self.config.num_satellites} satellites @ {self.config.orbit_altitude_km}km")
        print(f"  Weather: Rain at hour {self.config.rain_start_hour}, "
              f"Fog at hour {self.config.fog_start_hour}")
        print("=" * 70)

        for episode in range(num_episodes):
            n1_state, visible_sats, weather = self.env.reset()

            ep_reward_n1 = 0.0
            ep_reward_n2 = 0.0
            ep_data_rates = []
            ep_handovers = 0
            ep_fso_count = 0
            ep_total_count = 0

            for step in range(self.config.steps_per_episode):
                # ---- N1: Strategic Planner decides satellite and link type ----
                num_valid = len(visible_sats) * 2 if visible_sats else 1
                n1_action = self.n1_agent.select_action(n1_state, num_valid)

                # ---- Prepare N2 state based on N1's decision ----
                if visible_sats:
                    sat_idx = min(
                        n1_action // 2, len(visible_sats) - 1
                    )
                    link_type = n1_action % 2
                    n2_state = self.env._compute_resource_state(
                        visible_sats[sat_idx], link_type, weather
                    )
                else:
                    n2_state = np.zeros(self.env.get_n2_state_size())

                # ---- N2: Tactical Executor allocates resources ----
                n2_action = self.n2_agent.select_action(n2_state, add_noise=True)

                # ---- Environment step ----
                n1_next, n2_next, r_n1, r_n2, done, info = self.env.step(
                    n1_action, n2_action, visible_sats
                )

                # ---- Update agents ----
                # N1 update (Q-learning: online)
                next_visible = info.get('next_visible_sats', [])
                next_valid = len(next_visible) * 2 if next_visible else 1
                self.n1_agent.update(
                    n1_state, n1_action, r_n1, n1_next, done, next_valid
                )

                # N2 update (DDPG: experience replay)
                self.n2_agent.store_transition(
                    n2_state, n2_action, r_n2, n2_next, done
                )
                self.n2_agent.update()

                # Track metrics
                ep_reward_n1 += r_n1
                ep_reward_n2 += r_n2
                ep_data_rates.append(info['data_rate'])
                if info.get('handover', False):
                    ep_handovers += 1
                if info.get('link_type', 0) == 0:
                    ep_fso_count += 1
                ep_total_count += 1

                # Advance state
                n1_state = n1_next
                visible_sats = next_visible
                weather = info.get('next_weather', self.env.get_weather(self.env.current_time))

                if done:
                    break

            # Episode statistics
            avg_rate = np.mean(ep_data_rates) if ep_data_rates else 0
            fso_ratio = ep_fso_count / max(ep_total_count, 1)

            self.episode_rewards_n1.append(ep_reward_n1)
            self.episode_rewards_n2.append(ep_reward_n2)
            self.episode_data_rates.append(avg_rate)
            self.episode_handovers.append(ep_handovers)
            self.episode_fso_ratios.append(fso_ratio)

            if verbose and (episode + 1) % max(1, num_episodes // 20) == 0:
                n1_stats = self.n1_agent.get_stats()
                n2_stats = self.n2_agent.get_stats()
                print(
                    f"  Episode {episode + 1:4d}/{num_episodes} | "
                    f"R_N1: {ep_reward_n1:8.1f} | R_N2: {ep_reward_n2:8.1f} | "
                )

        print("=" * 70)
        print("  Training Complete!")
        print("=" * 70)

    def evaluate(self, num_episodes: int = 1, verbose: bool = True) -> dict:
        """Evaluate the trained agents without exploration."""
        print("\n" + "=" * 70)
        print("  Evaluation Phase")
        print("=" * 70)

        all_metrics = {
            'data_rates': [],
            'snr_values': [],
            'handovers': [],
            'link_types': [],
            'weather_conditions': [],
            'latencies': [],
            'power_usage': [],
            'bandwidth_usage': [],
            'timestamps': [],
        }

        original_epsilon = self.n1_agent.epsilon
        self.n1_agent.epsilon = 0.0  # Greedy for evaluation

        for episode in range(num_episodes):
            n1_state, visible_sats, weather = self.env.reset()
            ep_data_rates = []

            for step in range(self.config.steps_per_episode):
                num_valid = len(visible_sats) * 2 if visible_sats else 1
                n1_action = self.n1_agent.select_action(n1_state, num_valid)

                if visible_sats:
                    sat_idx = min(n1_action // 2, len(visible_sats) - 1)
                    link_type = n1_action % 2
                    n2_state = self.env._compute_resource_state(
                        visible_sats[sat_idx], link_type, weather
                    )
                else:
                    n2_state = np.zeros(self.env.get_n2_state_size())

                n2_action = self.n2_agent.select_action(n2_state, add_noise=False)

                n1_next, n2_next, r_n1, r_n2, done, info = self.env.step(
                    n1_action, n2_action, visible_sats
                )

                # Collect metrics
                time_hours = self.env.current_time / 3600.0
                all_metrics['timestamps'].append(time_hours)
                all_metrics['data_rates'].append(info['data_rate'])
                all_metrics['snr_values'].append(info['snr'])
                all_metrics['handovers'].append(int(info.get('handover', False)))
                all_metrics['link_types'].append(info['link_type'])
                all_metrics['weather_conditions'].append(info['weather'])
                all_metrics['latencies'].append(info.get('latency_ms', 0))
                all_metrics['power_usage'].append(info.get('power_ratio', 0))
                all_metrics['bandwidth_usage'].append(info.get('bandwidth_ratio', 0))
                ep_data_rates.append(info['data_rate'])

                n1_state = n1_next
                visible_sats = info.get('next_visible_sats', [])
                weather = info.get('next_weather', self.env.get_weather(self.env.current_time))

                if done:
                    break

            if verbose:
                rates = np.array(ep_data_rates)
                print(f"\n  Evaluation Episode {episode + 1}:")
                print(f"    Avg Data Rate: {np.mean(rates):.1f} Mbps")
                print(f"    Min Data Rate: {np.min(rates):.1f} Mbps")
                print(f"    Max Data Rate: {np.max(rates):.1f} Mbps")
                print(f"    QoS Satisfaction: {np.mean(rates >= self.config.min_data_rate_mbps) * 100:.1f}%")

                # Weather-specific analysis
                for wx in ['clear', 'rain', 'fog']:
                    wx_rates = [
                        r for r, w in zip(all_metrics['data_rates'], all_metrics['weather_conditions'])
                        if w == wx
                    ]
                    if wx_rates:
                        wx_links = [
                            lt for lt, w in zip(all_metrics['link_types'], all_metrics['weather_conditions'])
                            if w == wx
                        ]
                        fso_pct = sum(1 for lt in wx_links if lt == 0) / len(wx_links) * 100
                        print(f"    [{wx.upper():5s}] Avg Rate: {np.mean(wx_rates):7.1f} Mbps | "
                              f"FSO: {fso_pct:.0f}% | Steps: {len(wx_rates)}")

        self.n1_agent.epsilon = original_epsilon  # Restore
        return all_metrics

    def plot_results(self, eval_metrics: dict = None):
        """Plot training and evaluation results."""
        if not MATPLOTLIB_AVAILABLE:
            print("matplotlib not available. Skipping plots.")
            return

        fig, axes = plt.subplot()
        fig.suptitle(
            'Collaborative DRL for Hybrid FSO/RF LEO Satellite Network',
            fontsize=14, fontweight='bold',
        )

        # --- Training Curves ---
        # (1) Episode Rewards

        episodes = range(1, len(self.episode_rewards_n1) + 1)
        axes.plot(episodes, self.episode_rewards_n1, label='N1 (Strategic Planner)', alpha=0.7, color='blue')
        axes.plot(episodes, self.episode_rewards_n2, label='N2 (Tactical Executor)', alpha=0.7, color='red')
        # Smoothed
        window = max(len(self.episode_rewards_n1) // 20, 1)
        if len(self.episode_rewards_n1) > window:
            smooth_n1 = np.convolve(self.episode_rewards_n1, np.ones(window) / window, mode='valid')
            smooth_n2 = np.convolve(self.episode_rewards_n2, np.ones(window) / window, mode='valid')
            axes.plot(range(window, window + len(smooth_n1)), smooth_n1,
                    linewidth=2, color='darkblue', label='N1 (smoothed)')
            axes.plot(range(window, window + len(smooth_n2)), smooth_n2,
                    linewidth=2, color='darkred', label='N2 (smoothed)')
        axes.set_xlabel('Episode')
        axes.set_ylabel('Total Reward')
        axes.set_title('Training: Episode Rewards')
        axes.legend(fontsize=8)
        axes.grid(True, alpha=0.3)



# ============================================================================
# Baseline Agents for Comparison
# ============================================================================
class RandomBaseline:
    """Random satellite and resource allocation baseline."""

    def __init__(self, config: SimConfig):
        self.config = config

    def run(self, env: HybridFsoRfEnvironment, num_steps: int) -> dict:
        metrics = {'data_rates': [], 'handovers': [], 'link_types': []}
        n1_state, visible_sats, weather = env.reset()

        for _ in range(num_steps):
            if visible_sats:
                n1_action = random.randint(0, len(visible_sats) * 2 - 1)
            else:
                n1_action = 0
            n2_action = np.random.uniform(0.3, 1.0, size=2)
            n1_next, n2_next, r1, r2, done, info = env.step(n1_action, n2_action, visible_sats)

            metrics['data_rates'].append(info['data_rate'])
            metrics['handovers'].append(int(info.get('handover', False)))
            metrics['link_types'].append(info['link_type'])

            n1_state = n1_next
            visible_sats = info.get('next_visible_sats', [])
            weather = info.get('next_weather', env.get_weather(env.current_time))
            if done:
                break

        return metrics


class GreedyBaseline:
    """Greedy baseline: always pick highest-elevation satellite with FSO if clear."""

    def __init__(self, config: SimConfig):
        self.config = config

    def run(self, env: HybridFsoRfEnvironment, num_steps: int) -> dict:
        metrics = {'data_rates': [], 'handovers': [], 'link_types': []}
        n1_state, visible_sats, weather = env.reset()

        for _ in range(num_steps):
            if visible_sats:
                # Always pick first (highest elevation) satellite
                sat_idx = 0
                # Use FSO if clear, RF otherwise
                if weather.is_rain or weather.is_fog:
                    link_type = 1  # RF
                else:
                    link_type = 0  # FSO
                n1_action = sat_idx * 2 + link_type
            else:
                n1_action = 0

            n2_action = np.array([0.8, 0.8])  # Fixed high allocation
            n1_next, n2_next, r1, r2, done, info = env.step(n1_action, n2_action, visible_sats)

            metrics['data_rates'].append(info['data_rate'])
            metrics['handovers'].append(int(info.get('handover', False)))
            metrics['link_types'].append(info['link_type'])

            n1_state = n1_next
            visible_sats = info.get('next_visible_sats', [])
            weather = info.get('next_weather', env.get_weather(env.current_time))
            if done:
                break

        return metrics


class RFOnlyBaseline:
    """RF-only baseline: never uses FSO."""

    def __init__(self, config: SimConfig):
        self.config = config

    def run(self, env: HybridFsoRfEnvironment, num_steps: int) -> dict:
        metrics = {'data_rates': [], 'handovers': [], 'link_types': []}
        n1_state, visible_sats, weather = env.reset()

        for _ in range(num_steps):
            if visible_sats:
                # Pick highest elevation, always RF
                n1_action = 0 * 2 + 1  # sat 0, RF
            else:
                n1_action = 0
            n2_action = np.array([0.8, 0.8])
            n1_next, n2_next, r1, r2, done, info = env.step(n1_action, n2_action, visible_sats)

            metrics['data_rates'].append(info['data_rate'])
            metrics['handovers'].append(int(info.get('handover', False)))
            metrics['link_types'].append(info['link_type'])

            n1_state = n1_next
            visible_sats = info.get('next_visible_sats', [])
            weather = info.get('next_weather', env.get_weather(env.current_time))
            if done:
                break

        return metrics


def run_baselines(config: SimConfig):
    """Run baseline comparisons."""
    print("\n" + "=" * 70)
    print("  BASELINE COMPARISONS")
    print("=" * 70)

    num_steps = config.steps_per_episode
    results = {}

    # Random baseline
    env = HybridFsoRfEnvironment(config)
    baseline = RandomBaseline(config)
    metrics = baseline.run(env, num_steps)
    rates = np.array(metrics['data_rates'])
    results['Random'] = {
        'avg_rate': np.mean(rates),
        'qos': np.mean(rates >= config.min_data_rate_mbps) * 100,
        'handovers': sum(metrics['handovers']),
    }

    # Greedy baseline
    env = HybridFsoRfEnvironment(config)
    baseline = GreedyBaseline(config)
    metrics = baseline.run(env, num_steps)
    rates = np.array(metrics['data_rates'])
    results['Greedy'] = {
        'avg_rate': np.mean(rates),
        'qos': np.mean(rates >= config.min_data_rate_mbps) * 100,
        'handovers': sum(metrics['handovers']),
    }

    # RF-only baseline
    env = HybridFsoRfEnvironment(config)
    baseline = RFOnlyBaseline(config)
    metrics = baseline.run(env, num_steps)
    rates = np.array(metrics['data_rates'])
    results['RF-Only'] = {
        'avg_rate': np.mean(rates),
        'qos': np.mean(rates >= config.min_data_rate_mbps) * 100,
        'handovers': sum(metrics['handovers']),
    }

    print(f"\n  {'Method':<25s} {'Avg Rate (Mbps)':<18s} {'QoS Sat. (%)':<15s} {'Handovers':<12s}")
    print(f"  {'─' * 70}")
    for name, res in results.items():
        print(f"  {name:<25s} {res['avg_rate']:<18.2f} {res['qos']:<15.1f} {res['handovers']:<12d}")

    return results


# ============================================================================
# Main Execution
# ============================================================================
def main():
    """Main function to run the full collaborative DRL framework."""

    # Configuration
    config = SimConfig(
        num_episodes=50,          # Increase for better convergence (e.g., 500+)
        steps_per_episode=480,    # 8 hours at 1-minute steps (reduce for faster demo)
        max_visible_satellites=6,
        q_learning_rate=0.05,
        q_epsilon_decay=0.999,
        ddpg_actor_lr=3e-4,
        ddpg_critic_lr=1e-3,
        ddpg_batch_size=64,
        ddpg_noise_std=0.3,
    )

    # Set random seeds for reproducibility
    np.random.seed(42)
    random.seed(42)
    if TORCH_AVAILABLE:
        torch.manual_seed(42)

    # ---- Phase 1: Run Baselines ----
    baseline_results = run_baselines(config)

    # ---- Phase 2: Train Collaborative DRL ----
    framework = CollaborativeDRLFramework(config)
    framework.train(verbose=True)

    # ---- Phase 3: Evaluate ----
    eval_config = SimConfig(
        steps_per_episode=1440,   # Full 24-hour evaluation
        max_visible_satellites=config.max_visible_satellites,
    )
    framework.env = HybridFsoRfEnvironment(eval_config)  # Fresh env for eval
    eval_metrics = framework.evaluate(num_episodes=1, verbose=True)

    # ---- Phase 4: Summary ----
    framework.print_summary(eval_metrics)

    # Add DRL results to baseline comparison
    if eval_metrics['data_rates']:
        drl_rates = np.array(eval_metrics['data_rates'])
        baseline_results['Collab-DRL'] = {
            'avg_rate': np.mean(drl_rates),
            'qos': np.mean(drl_rates >= config.min_data_rate_mbps) * 100,
            'handovers': sum(eval_metrics['handovers']),
        }

    print(f"\n  {'Method':<25s} {'Avg Rate (Mbps)':<18s} {'QoS Sat. (%)':<15s} {'Handovers':<12s}")
    print(f"  {'─' * 70}")
    for name, res in baseline_results.items():
        marker = " ◄" if name == 'Collab-DRL' else ""
        print(f"  {name:<25s} {res['avg_rate']:<18.2f} {res['qos']:<15.1f} {res['handovers']:<12d}{marker}")

    # ---- Phase 5: Plot ----
    framework.plot_results(eval_metrics)

    print("\n  Done! ✓")
    return framework, eval_metrics, baseline_results


if __name__ == "__main__":
    framework, eval_metrics, baseline_results = main()


