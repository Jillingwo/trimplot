# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import os
import re
from matplotlib import cm, colors

st.set_page_config(layout="wide")

# ----------------------------
# Loading helpers
# ----------------------------
def load_file(file, sample_name, mode):
    df = pd.read_csv(file, skiprows=3, header=None, usecols=[0, 1],
                     names=["Pos_cm", "Dia_mils"])
    df = df.dropna().replace("", np.nan).dropna()
    df["Pos_cm"] = pd.to_numeric(df["Pos_cm"], errors="coerce")
    df["Dia_mils"] = pd.to_numeric(df["Dia_mils"], errors="coerce")
    df = df.dropna(subset=["Pos_cm", "Dia_mils"])
    df["Sample"] = sample_name
    df["Mode"] = mode
    return df

def filename_stem(uploaded_file):
    return os.path.splitext(uploaded_file.name)[0]

def normalize_key(name_stem: str) -> str:
    s = name_stem.lower()
    tokens = ["_dry_alignedto35", "_hydrated_alignedto35", "_alignedto35",
              "dry", "hydrated", "wet"]
    for t in tokens:
        s = s.replace(t, "")
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s

# ----------------------------
# Segment detection
# ----------------------------
def detect_smart_segments(df, mode, threshold, pos_min=5, pos_max=30, max_gap=0.01):
    subset = df[(df['Mode'].str.lower().str.strip() == mode.lower().strip()) &
                (df['Pos_cm'] >= pos_min) & (df['Pos_cm'] <= pos_max)]
    segments = []

    for sample, group in subset.groupby('Sample'):
        group = group.sort_values('Pos_cm').reset_index(drop=True)
        od = group['Dia_mils'].values
        pos = group['Pos_cm'].values
        n = len(od)
        used = np.full(n, False)
        local_segments = []

        i = 0
        while i < n:
            if od[i] > threshold and not used[i]:
                segment_indices = [i]
                left = i - 1
                right = i + 1
                while True:
                    left_val = od[left] if (left >= 0 and not used[left] and pos[left] >= pos_min) else -np.inf
                    right_val = od[right] if (right < n and not used[right] and pos[right] <= pos_max) else -np.inf

                    if left_val > right_val:
                        candidate_idx = left; left -= 1
                    elif right_val > -np.inf:
                        candidate_idx = right; right += 1
                    else:
                        break

                    temp_indices = segment_indices + [candidate_idx]
                    if np.mean(od[temp_indices]) >= threshold:
                        segment_indices = temp_indices
                    else:
                        break

                for direction in ['forward', 'backward']:
                    for step in range(1, 4):
                        if direction == 'forward':
                            idx = segment_indices[-1] + step
                            if idx < n and not used[idx] and pos[idx] <= pos_max:
                                temp = segment_indices + [idx]
                                if np.mean(od[temp]) >= threshold:
                                    segment_indices = temp
                        else:
                            idx = segment_indices[0] - step
                            if idx >= 0 and not used[idx] and pos[idx] >= pos_min:
                                temp = [idx] + segment_indices
                                if np.mean(od[temp]) >= threshold:
                                    segment_indices = temp

                used[segment_indices] = True
                segment_pos = pos[segment_indices]
                local_segments.append({
                    'Sample': sample,
                    'Start_Pos': float(segment_pos.min()),
                    'End_Pos': float(segment_pos.max()),
                    'Length_cm': float(segment_pos.max() - segment_pos.min()),
                    'Avg_OD': float(np.mean(od[segment_indices])),
                    'Points': int(len(segment_indices)),
                    'Bridged': False
                })
                i = segment_indices[-1] + 1
            else:
                i += 1

        local_segments.sort(key=lambda x: -x['Points'])
        merged_segments = []
        used_indices = set()
        for i, a in enumerate(local_segments):
            if i in used_indices:
                continue
            merged = False
            for j, b in enumerate(local_segments):
                if i != j and j not in used_indices:
                    if abs(b['Start_Pos'] - a['End_Pos']) <= max_gap:
                        mask = (group['Pos_cm'] >= a['Start_Pos']) & (group['Pos_cm'] <= b['End_Pos'])
                        avg = group.loc[mask, 'Dia_mils'].mean()
                        if avg >= threshold:
                            merged_segments.append({
                                'Sample': a['Sample'],
                                'Start_Pos': a['Start_Pos'],
                                'End_Pos': b['End_Pos'],
                                'Length_cm': float(b['End_Pos'] - a['Start_Pos']),
                                'Avg_OD': float(avg),
                                'Points': int(mask.sum()),
                                'Bridged': True
                            })
                            used_indices.update([i, j])
                            merged = True
                            break
            if not merged:
                merged_segments.append(a)

        segments.extend(merged_segments)

    return pd.DataFrame(segments)

# ----------------------------
# Utility
# ----------------------------
def maybe_smooth(series, window):
    if window and window > 1:
        return series.rolling(window=int(window), center=True, min_periods=1).mean()
    return series

# ----------------------------
# UI
# ----------------------------
st.title("OD Segment Analyzer (No Alignment)")

dry_files = st.file_uploader("Dry CSV files", type=["csv"], accept_multiple_files=True, key="dry")
wet_files = st.file_uploader("Hydrated CSV files", type=["csv"], accept_multiple_files=True, key="wet")

long_df = pd.DataFrame()
dry_name_map = {}
wet_name_map = {}

if dry_files:
    for dry_file in dry_files:
        stem = filename_stem(dry_file)
        key = normalize_key(stem)
        dry_name_map[key] = stem
        df = load_file(dry_file, stem, "Dry")
        long_df = pd.concat([long_df, df], ignore_index=True)

if wet_files:
    for wet_file in wet_files:
        stem = filename_stem(wet_file)
        key = normalize_key(stem)
        wet_name_map[key] = stem
        df = load_file(wet_file, stem, "Wet")
        long_df = pd.concat([long_df, df], ignore_index=True)

if long_df.empty:
    st.info("Upload Dry and/or Hydrated CSV files to begin.")
    st.stop()

available_modes = []
if not long_df[long_df["Mode"].str.lower().eq("dry")].empty:
    available_modes.append("Dry")
if not long_df[long_df["Mode"].str.lower().eq("wet")].empty:
    available_modes.append("Wet")
if not available_modes:
    st.error("No valid data found in uploaded files.")
    st.stop()

mode = st.selectbox("Select Mode", options=available_modes)
threshold_input = st.text_input("OD thresholds (comma-separated)", "12.4,12.5")
pos_min = st.number_input("Minimum Pos (cm)", value=5.0)
pos_max = st.number_input("Maximum Pos (cm)", value=30.0)
min_points = st.number_input("Ignore segments shorter than this many points", value=1, step=1)

show_od_distribution = st.checkbox("Show OD value distribution", value=True)
marker_size = st.slider("Marker size", 0.0, 20.0, 2.0, 0.1)
line_width = st.slider("Line width", 0.5, 5.0, 1.0, 0.1)
connect_lines = st.checkbox("Connect points with lines", value=True)

od_smooth_window = st.number_input("Smoothing window (OD; 1 = none)", value=1, step=1)
show_dry_on_wet = st.checkbox("Show Dry trace behind Wet (when paired)", value=True)

od_ymin = st.number_input("OD Trace Y-axis min (0 = auto)", value=0.0)
od_ymax = st.number_input("OD Trace Y-axis max (0 = auto)", value=0.0)
od_points_ymax = st.number_input("Histogram Y-axis max (0 = auto)", value=0.0)

include_thickness = st.checkbox("Include Thickness (Wet - Dry)", value=False)
if include_thickness:
    thickness_smooth_window = st.number_input("Smoothing window (Thickness; 1 = none)", value=1, step=1)
    thick_ymin = st.number_input("Thickness Y-axis min (0 = auto)", value=0.0)
    thick_ymax = st.number_input("Thickness Y-axis max (0 = auto)", value=0.0)

bin_width = st.number_input("Segment histogram bin width (cm)", value=0.1)
y_grid_step = st.number_input("Histogram Y gridline step", value=1, step=1)
x_max_limit = st.number_input("Histogram X-axis max (0 = auto)", value=0.0)
seglen_ymax = st.number_input("Segment length histogram Y-axis max (0 = auto)", value=0.0)


# ----------------------------
# Run analysis
# ----------------------------
if st.button("Run Analysis"):
    thresholds = [float(t.strip()) for t in threshold_input.split(',') if t.strip()]

    # OD summary
    st.subheader("OD Summary Across Samples")
    mode_df = long_df[(long_df['Mode'].str.lower() == mode.lower()) &
                      (long_df['Pos_cm'] >= pos_min) &
                      (long_df['Pos_cm'] <= pos_max)]
    if mode_df.empty:
        st.warning(f"No data found for mode: {mode}")
    else:
        if show_od_distribution:
            st.markdown(f"**Distribution of Individual OD Values ({mode})**")
            od_vals = mode_df["Dia_mils"].values
            fig_dist, ax_dist = plt.subplots(figsize=(12, 3))
            ax_dist.hist(od_vals, bins=50, edgecolor='black', alpha=0.7)
            ax_dist.set_xlabel("OD (mils)")
            ax_dist.set_ylabel("Frequency")
            if od_points_ymax and od_points_ymax > 0:
                ax_dist.set_ylim(0, od_points_ymax)
            ax_dist.grid(True, linestyle='--', alpha=0.6)
            st.pyplot(fig_dist)

        # --- Mean OD with proper averaging across samples ---
        # Round positions so multiple samples line up
        mode_df["Pos_r"] = mode_df["Pos_cm"].round(2)  # bin at 0.01 cm

        od_mean = mode_df.groupby("Pos_r")["Dia_mils"].mean()
        od_std  = mode_df.groupby("Pos_r")["Dia_mils"].std().fillna(0.0)
        od_upper = od_mean + 1.96 * od_std
        od_lower = od_mean - 1.96 * od_std

        fig_sum, ax_sum = plt.subplots(figsize=(12, 5))
        ax_sum.plot(od_mean.index, od_mean.values, label="Mean OD")
        ax_sum.fill_between(od_mean.index, od_lower, od_upper,
                            color="blue", alpha=0.2, label="~95% band")
        ax_sum.set_xlabel("Position (cm)")
        ax_sum.set_ylabel("OD (mils)")
        ax_sum.legend()
        st.pyplot(fig_sum)


    # Segment analysis
    segment_results = {}
    for threshold in thresholds:
        segs = detect_smart_segments(long_df, mode, threshold, pos_min, pos_max)
        segs = segs[segs['Points'] >= int(min_points)]
        segment_results[threshold] = segs

        st.subheader(f"Segment Length Distribution for OD > {threshold}")
        if segs.empty:
            st.info("No qualifying segments at this threshold.")
        else:
            csv_bytes = segs.to_csv(index=False).encode()
            st.download_button(f"Download Segments CSV (OD>{threshold})",
                               data=csv_bytes,
                               file_name=f"segments_od_gt_{threshold}.csv")

            num_samples_mode = mode_df['Sample'].nunique()
            if num_samples_mode == 0:
                num_samples_mode = 1
            bins = np.arange(0, max(10.0, segs['Length_cm'].max() + bin_width), bin_width)
            hist_vals, bin_edges = np.histogram(segs['Length_cm'], bins=bins)
            norm_counts = hist_vals / num_samples_mode

            fig_h, ax_h = plt.subplots(figsize=(12, 5))
            ax_h.bar(bin_edges[:-1], norm_counts, width=bin_width, edgecolor='black')
            ymax_auto = max(norm_counts) * 1.2 if len(norm_counts) and max(norm_counts) > 0 else 1.0
            ymax = od_points_ymax if od_points_ymax > 0 else ymax_auto
            if y_grid_step > 0:
                ax_h.yaxis.set_major_locator(MultipleLocator(y_grid_step))
            xmax = x_max_limit if x_max_limit > 0 else max(10.0, (segs['Length_cm'].max() + 0.5))
            ax_h.set_xlim(0, xmax)
            if seglen_ymax > 0:
                ax_h.set_ylim(0, seglen_ymax)
            else:
                ax_h.set_ylim(0, ymax)
            ax_h.grid(axis='y', linestyle='--', alpha=0.7)
            ax_h.set_xlabel("Segment Length (cm)")
            ax_h.set_ylabel("Avg Count per Sample")
            ax_h.set_title(f"Segment Length Distribution for OD > {threshold}")
            st.pyplot(fig_h)

    # OD traces with highlights
    for threshold in thresholds:
        st.subheader(f"OD Traces (Threshold {threshold})")
        segs_all = segment_results.get(threshold, pd.DataFrame())
        if not segs_all.empty:
            len_min = float(segs_all["Length_cm"].min())
            len_max = float(segs_all["Length_cm"].max())
            if len_max == len_min:
                len_max += 1e-9
            cmap = cm.get_cmap("YlOrBr")
            norm = colors.Normalize(vmin=len_min, vmax=len_max)
        else:
            cmap = None
            norm = None

        samples = mode_df['Sample'].unique()
        linestyle = '-' if connect_lines else 'None'

        for sample in samples:
            df_samp = long_df[(long_df['Sample'] == sample) &
                              (long_df['Mode'].str.lower() == mode.lower())].sort_values('Pos_cm')

            fig, ax = plt.subplots(figsize=(10, 4))
            y_sm = maybe_smooth(df_samp['Dia_mils'], od_smooth_window)
            ax.plot(df_samp['Pos_cm'], y_sm,
                    marker='o', markersize=marker_size, linewidth=line_width,
                    linestyle=linestyle, label=f"{mode}")

            ax.axhline(y=threshold, color='green', linestyle='--', linewidth=1)

            if mode.lower() == "wet" and show_dry_on_wet and dry_name_map:
                wet_key = normalize_key(sample)
                paired_dry_name = dry_name_map.get(wet_key)
                if paired_dry_name:
                    df_dry = long_df[(long_df['Sample'] == paired_dry_name) &
                                     (long_df['Mode'].str.lower() == "dry")].sort_values('Pos_cm')
                    if not df_dry.empty:
                        y_dry = maybe_smooth(df_dry['Dia_mils'], od_smooth_window)
                        ax.plot(df_dry['Pos_cm'], y_dry,
                                marker='o', markersize=marker_size, linewidth=line_width,
                                linestyle=linestyle, color='gray', alpha=0.5)

            segs_for_sample = segs_all[segs_all['Sample'] == sample] if not segs_all.empty else pd.DataFrame()
            for _, seg in segs_for_sample.iterrows():
                ax.axvspan(seg['Start_Pos'], seg['End_Pos'], color="yellow", alpha=0.3)

            if od_ymin or od_ymax:
                ax.set_ylim(bottom=(od_ymin if od_ymin else None),
                            top=(od_ymax if od_ymax else None))
            ax.set_xlim(pos_min, pos_max)
            ax.set_title(f"{sample} | OD Trace")
            ax.set_xlabel("Position (cm)")
            ax.set_ylabel("OD (mils)")
            ax.xaxis.set_ticks_position('top')
            ax.xaxis.set_minor_locator(MultipleLocator(1))
            st.pyplot(fig)

    # Thickness analysis
    if include_thickness and dry_name_map and wet_name_map:
        st.subheader("Thickness (Wet - Dry)")

        paired_keys = sorted(set(dry_name_map.keys()).intersection(set(wet_name_map.keys())))
        per_sample_thick = []
        global_min = None
        global_max = None

        for key in paired_keys:
            dry_name = dry_name_map[key]
            wet_name = wet_name_map[key]

            df_dry = long_df[(long_df['Sample'] == dry_name) & (long_df['Mode'].str.lower() == "dry")][["Pos_cm","Dia_mils"]] \
                        .rename(columns={"Dia_mils":"Dia_mils_dry"}).sort_values("Pos_cm")
            df_wet = long_df[(long_df['Sample'] == wet_name) & (long_df['Mode'].str.lower() == "wet")][["Pos_cm","Dia_mils"]] \
                        .rename(columns={"Dia_mils":"Dia_mils_wet"}).sort_values("Pos_cm")
            if df_dry.empty or df_wet.empty:
                continue

            # Anchor near 35 cm
            dry_35 = df_dry.iloc[(df_dry["Pos_cm"] - 35.0).abs().argmin()]["Pos_cm"]
            wet_35 = df_wet.iloc[(df_wet["Pos_cm"] - 35.0).abs().argmin()]["Pos_cm"]
            delta  = dry_35 - wet_35
            df_wet_aligned = df_wet.copy()
            df_wet_aligned["Pos_cm"] = df_wet_aligned["Pos_cm"] + delta

            # Round both to 3 decimals
            df_dry_round = df_dry.copy()
            df_wet_round = df_wet_aligned.copy()
            df_dry_round["Pos_r"] = df_dry_round["Pos_cm"].round(3)
            df_wet_round["Pos_r"] = df_wet_round["Pos_cm"].round(3)

            # Inner-join
            df_thick = pd.merge(df_wet_round[["Pos_cm","Pos_r","Dia_mils_wet"]],
                                df_dry_round[["Pos_cm","Pos_r","Dia_mils_dry"]],
                                on="Pos_r", how="inner",
                                suffixes=("_wet", "_dry")).dropna()

            if df_thick.empty:
                continue

            df_thick = df_thick.rename(columns={"Pos_cm_wet":"Pos_cm"}).sort_values("Pos_cm")
            df_thick["Thickness_raw"] = df_thick["Dia_mils_wet"] - df_thick["Dia_mils_dry"]
            df_thick["Thickness_smooth"] = maybe_smooth(df_thick["Thickness_raw"], thickness_smooth_window)
            df_thick["Sample_Wet"] = wet_name
            df_thick["Sample_Dry"] = dry_name

            tmin = float(df_thick["Thickness_raw"].min())
            tmax = float(df_thick["Thickness_raw"].max())
            global_min = tmin if global_min is None else min(global_min, tmin)
            global_max = tmax if global_max is None else max(global_max, tmax)

            per_sample_thick.append((wet_name, df_thick))

        if not per_sample_thick:
            st.info("No overlapping positions after rounding/anchoring; no thickness plots generated.")
        else:
            y_bottom = thick_ymin if thick_ymin > 0 else global_min
            y_top    = thick_ymax if thick_ymax > 0 else global_max

            all_frames = []
            for wet_name, df_thick in per_sample_thick:
                fig_t, ax_t = plt.subplots(figsize=(10, 4))
                linestyle = '-' if connect_lines else 'None'
                ax_t.plot(df_thick["Pos_cm"], df_thick["Thickness_raw"],
                          marker='o', markersize=marker_size, linestyle=linestyle,
                          alpha=0.30, label="Raw")
                ax_t.plot(df_thick["Pos_cm"], df_thick["Thickness_smooth"],
                          linestyle='-', label="Smoothed")
                ax_t.set_xlim(pos_min, pos_max)
                if (y_bottom is not None) and (y_top is not None) and (y_top > y_bottom):
                    ax_t.set_ylim(y_bottom, y_top)
                ax_t.set_title(f"{wet_name} | Thickness (Wet - Dry)")
                ax_t.set_xlabel("Position (cm)")
                ax_t.set_ylabel("Thickness (mils)")
                ax_t.legend()
                ax_t.xaxis.set_ticks_position('top')
                ax_t.xaxis.set_minor_locator(MultipleLocator(1))
                st.pyplot(fig_t)

                st.download_button(f"Download Thickness CSV ({wet_name})",
                                   data=df_thick.to_csv(index=False).encode(),
                                   file_name=f"thickness_{wet_name}.csv")
                all_frames.append(df_thick.assign(Sample=wet_name))

            combined_df = pd.concat(all_frames, ignore_index=True)
            st.download_button("Download Combined Thickness CSV",
                               data=combined_df.to_csv(index=False).encode(),
                               file_name="thickness_all_samples.csv")
            # Round positions so multiple samples align
            combined_df["Pos_r"] = combined_df["Pos_cm"].round(2)

            tmean = combined_df.groupby("Pos_r")["Thickness_smooth"].mean()
            tstd  = combined_df.groupby("Pos_r")["Thickness_smooth"].std().fillna(0.0)

            tlower = tmean - 1.96 * tstd
            tupper = tmean + 1.96 * tstd

            fig_sum_t, ax_sum_t = plt.subplots(figsize=(12, 5))
            ax_sum_t.plot(tmean.index, tmean.values, label="Mean Thickness (smoothed)")
            ax_sum_t.fill_between(tmean.index, tlower, tupper, color="blue", alpha=0.2, label="~95% band")
            ax_sum_t.set_xlabel("Position (cm)")
            ax_sum_t.set_ylabel("Thickness (mils)")
            ax_sum_t.legend()
            st.pyplot(fig_sum_t)
elif include_thickness:
    st.info("To compute thickness, upload both Dry and Hydrated files for the same samples.")
