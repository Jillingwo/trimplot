import os
import io
import pandas as pd
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

def find_step_bounds(dia, pos, trigger=10.0):
    n = len(dia)
    first_idx = next((i for i, d in enumerate(dia) if d > trigger), None)
    if first_idx is None:
        return None, None

    top_idx, bottom_idx = None, None
    for j in range(first_idx + 2, n):
        if dia[j] <= dia[j - 1] and dia[j - 1] <= dia[j - 2]:
            top_idx = j - 2
            break
    for j in range(first_idx, 1, -1):
        if dia[j] <= dia[j - 1] and dia[j - 1] <= dia[j - 2]:
            bottom_idx = j
            break

    bottom_pos = pos[bottom_idx] if bottom_idx is not None else None
    top_pos = pos[top_idx] if top_idx is not None else None
    return bottom_pos, top_pos

def save_aligned_csv(original_path, df_raw, df_aligned):
    with open(original_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    header_lines = lines[:2]
    original_header = lines[2].strip() if len(lines) >= 3 else "Pos_cm,Dia_mils"

    df_save = pd.DataFrame({
        "Pos_cm": df_aligned["Pos_cm"],
        "Dia_mils": df_aligned["Dia_mils"],
        "manual Pos": df_raw["Pos_cm"]
    })

    output = io.StringIO()
    for line in header_lines:
        output.write(line)
    output.write(original_header + ", \n")
    # FIX: force Unix line endings
    df_save.to_csv(output, index=False, header=False, lineterminator="\n")

    return output.getvalue()

def align_pair(dry_path, wet_path, dry_out_dir, wet_out_dir, step_trigger=10.0):
    df_dry_raw = pd.read_csv(dry_path, skiprows=3, header=None, names=["Pos_cm", "Dia_mils"]).dropna()
    df_wet_raw = pd.read_csv(wet_path, skiprows=3, header=None, names=["Pos_cm", "Dia_mils"]).dropna()

    df_dry = df_dry_raw.copy()
    df_wet = df_wet_raw.copy()

    dry_bottom, dry_top = find_step_bounds(df_dry['Dia_mils'].values, df_dry['Pos_cm'].values, step_trigger)
    wet_bottom, wet_top = find_step_bounds(df_wet['Dia_mils'].values, df_wet['Pos_cm'].values, step_trigger)

    if dry_top is not None:
        shift_dry = 35 - dry_top
        df_dry["Pos_cm"] += shift_dry
        if dry_bottom is not None:
            dry_bottom += shift_dry
    if dry_bottom is not None and wet_bottom is not None:
        shift_wet = dry_bottom - wet_bottom
        df_wet["Pos_cm"] += shift_wet

    dry_csv = save_aligned_csv(dry_path, df_dry_raw, df_dry)
    wet_csv = save_aligned_csv(wet_path, df_wet_raw, df_wet)

    os.makedirs(dry_out_dir, exist_ok=True)
    os.makedirs(wet_out_dir, exist_ok=True)

    dry_base = os.path.splitext(os.path.basename(dry_path))[0]
    wet_base = os.path.splitext(os.path.basename(wet_path))[0]

    dry_out_path = os.path.join(dry_out_dir, f"{dry_base}_Dry_Alignedto35.csv")
    wet_out_path = os.path.join(wet_out_dir, f"{wet_base}_Hydrated_Alignedto35.csv")

    # FIX: disable newline translation
    with open(dry_out_path, "w", encoding="utf-8", newline="") as f:
        f.write(dry_csv)
    with open(wet_out_path, "w", encoding="utf-8", newline="") as f:
        f.write(wet_csv)

    print(f"[✓] Aligned: {dry_base} → {dry_out_path}")
    print(f"[✓] Aligned: {wet_base} → {wet_out_path}")

def main():
    root = tk.Tk()
    root.withdraw()

    print("Select Dry CSV files...")
    dry_files = filedialog.askopenfilenames(title="Select Dry CSV files", filetypes=[("CSV files", "*.csv")])
    print("Select Hydrated CSV files...")
    wet_files = filedialog.askopenfilenames(title="Select Hydrated CSV files", filetypes=[("CSV files", "*.csv")])

    if not dry_files or not wet_files:
        messagebox.showerror("Error", "File selection was cancelled.")
        return

    if len(dry_files) != len(wet_files):
        messagebox.showerror("Mismatch", "You must select the same number of Dry and Hydrated files.")
        return

    try:
        step_trigger = float(simpledialog.askstring("Step Trigger", "Enter step trigger value (e.g. 10.0):"))
    except Exception:
        messagebox.showerror("Invalid Input", "Invalid number entered for step trigger.")
        return

    dry_out_dir = os.path.join(os.path.dirname(dry_files[0]), "Dry Aligned")
    wet_out_dir = os.path.join(os.path.dirname(wet_files[0]), "Hydrated Aligned")

    for dry, wet in zip(dry_files, wet_files):
        align_pair(dry, wet, dry_out_dir, wet_out_dir, step_trigger=step_trigger)

    messagebox.showinfo("Done", "All files aligned and saved to 'Dry Aligned' and 'Hydrated Aligned' folders.")

if __name__ == "__main__":
    main()
