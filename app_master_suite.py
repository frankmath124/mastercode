import streamlit as st
import numpy as np
import math
import copy
import itertools
import pandas as pd
import json
import re
import easyocr
import gc
import threading
from PIL import Image
from simulator_engine import (
    kingshot_multirally_sim2, TroopSide, load_hero_db,
    get_hero_card_bonuses, swap_lead_heroes_stats,
    simulate_bear_trap, optimize_bear_ratio
)

# Establish a global threading lock for the OCR engine
if "ocr_lock" not in st.session_state:
    st.session_state["ocr_lock"] = threading.Lock()

# =========================================================================
# --- OCR BATTLE REPORT SCANNER ENGINE ---
# =========================================================================
@st.cache_resource
def load_ocr_reader():
    """Initializes the EasyOCR reader once and caches it in memory."""
    return easyocr.Reader(['en'], gpu=False)

def scan_battle_report_side_by_side(image_file):
    """Parses a side-by-side battle report using Y-coordinate row grouping and a thread lock."""
    reader = load_ocr_reader()

    with st.session_state["ocr_lock"]:
        image = Image.open(image_file)
        image_np = np.array(image)
        midpoint = image_np.shape[1] / 2

        results = reader.readtext(image_np, detail=1)

        blocks = []
        for bbox, text, prob in results:
            y_center = (bbox[0][1] + bbox[2][1]) / 2
            x_center = (bbox[0][0] + bbox[1][0]) / 2
            blocks.append({'text': text.lower().strip(), 'x': x_center, 'y': y_center})

        blocks.sort(key=lambda b: b['y'])

        rows = []
        current_row = []
        last_y = -100
        for b in blocks:
            if abs(b['y'] - last_y) > 20 and current_row:
                rows.append(current_row)
                current_row = []
            current_row.append(b)
            last_y = b['y']
        if current_row:
            rows.append(current_row)

        left_stats, right_stats = {}, {}

        labels_map = {
            'ia': ['infantry', 'attack'], 'id': ['infantry', 'defense'], 'il': ['infantry', 'lethality'], 'ih': ['infantry', 'health'],
            'ca': ['cavalry', 'attack'],  'cd': ['cavalry', 'defense'],  'cl': ['cavalry', 'lethality'],  'ch': ['cavalry', 'health'],
            'aa': ['archer', 'attack'],   'ad': ['archer', 'defense'],   'al': ['archer', 'lethality'],   'ah': ['archer', 'health']
        }

        for row in rows:
            row_text = " ".join([b['text'] for b in row])
            matched_key = None

            for key, keywords in labels_map.items():
                if all(kw in row_text for kw in keywords):
                    matched_key = key
                    break

            if matched_key:
                for b in row:
                    num_match = re.search(r'(\d+[\d\.]*)', b['text'].replace(',', ''))
                    if num_match:
                        try:
                            val = float(num_match.group(1))
                            if b['x'] < midpoint - 20:
                                left_stats[matched_key] = val
                            elif b['x'] > midpoint + 20:
                                right_stats[matched_key] = val
                        except Exception:
                            pass

        del image
        del image_np
        gc.collect()

    return left_stats, right_stats

# =========================================================================
# --- ATLAS DATABASES ---
# =========================================================================
def load_governor_gear_atlas():
    """Index 0 is 'None'. Index 1 = 'Green 0★', Index 58 = 'Red T6 3★'."""
    gov_tier_names = [
        "None", "Green 0★", "Green 1★", "Blue 0★", "Blue 1★", "Blue 2★", "Blue 3★",
        "Purple 0★", "Purple 1★", "Purple 2★", "Purple 3★", "Purple T1 0★", "Purple T1 1★", "Purple T1 2★", "Purple T1 3★",
        "Gold 0★", "Gold 1★", "Gold 2★", "Gold 3★", "Gold T1 0★", "Gold T1 1★", "Gold T1 2★", "Gold T1 3★",
        "Gold T2 0★", "Gold T2 1★", "Gold T2 2★", "Gold T2 3★", "Gold T3 0★", "Gold T3 1★", "Gold T3 2★", "Gold T3 3★",
        "Red 0★", "Red 1★", "Red 2★", "Red 3★", "Red T1 0★", "Red T1 1★", "Red T1 2★", "Red T1 3★",
        "Red T2 0★", "Red T2 1★", "Red T2 2★", "Red T2 3★", "Red T3 0★", "Red T3 1★", "Red T3 2★", "Red T3 3★",
        "Red T4 0★", "Red T4 1★", "Red T4 2★", "Red T4 3★", "Red T5 0★", "Red T5 1★", "Red T5 2★", "Red T5 3★",
        "Red T6 0★", "Red T6 1★", "Red T6 2★", "Red T6 3★"
    ]
    gov_costs_satin = [0, 1500, 3800, 7000, 9700, 1000, 1000, 1500, 1500, 6500, 8000, 10000, 11000, 13000, 15000, 22000, 23000, 25000, 26000, 28000, 30000, 32000, 35000, 38000, 43000, 45000, 48000, 60000, 70000, 80000, 90000, 108000, 114000, 121000, 128000, 154000, 163000, 173000, 183000, 220000, 233000, 247000, 264000, 288000, 302000, 317000, 333000, 358000, 384000, 403000, 423000, 451000, 479000, 507000, 535000, 548000, 565000, 582000, 599000]
    gov_costs_threads = [0, 15, 40, 70, 95, 10, 10, 15, 15, 65, 80, 95, 110, 130, 160, 220, 230, 250, 260, 280, 300, 320, 340, 360, 430, 460, 500, 600, 700, 800, 900, 1080, 1140, 1210, 1280, 1540, 1630, 1730, 1830, 2200, 2330, 2470, 2640, 2880, 3020, 3170, 3330, 3580, 3840, 4030, 4230, 4510, 4790, 5070, 5350, 5480, 5650, 5820, 5990]
    gov_costs_vision = [0, 0, 0, 0, 0, 45, 50, 60, 70, 40, 50, 60, 70, 85, 100, 40, 40, 45, 45, 45, 55, 55, 55, 55, 75, 80, 85, 120, 140, 160, 180, 220, 230, 240, 250, 300, 320, 340, 360, 430, 460, 490, 520, 570, 600, 630, 660, 720, 770, 810, 850, 910, 970, 1030, 1090, 1110, 1140, 1170, 1210]
    gov_stat_deltas = [0.0, 9.35, 3.40, 4.25, 4.25, 4.25, 4.25, 4.25, 2.89, 2.89, 2.89, 2.89, 2.89, 2.89, 2.89, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.55, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.75, 2.75, 2.75, 2.75, 2.75, 2.75, 2.75, 2.75, 3.00, 3.00, 3.00, 3.00, 3.00, 3.00, 3.00, 3.00]
    gov_set_bonuses = [0.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0, 7.0, 7.0, 7.0, 7.0, 8.0, 8.0, 8.0, 8.0, 9.0, 9.0, 9.0, 9.0, 10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0, 12.0, 14.0, 14.0, 14.0, 14.0, 16.5, 16.5, 16.5, 16.5, 19.5, 19.5, 19.5, 19.5, 23.0, 23.0, 23.0, 23.0, 26.5, 26.5, 26.5, 26.5, 30.0, 30.0, 30.0, 30.0]
    gov_score_deltas = [
        0, 1125, 1875, 3000, 4500, 5100, 5400,
        3230, 3230, 3225, 3225, 3440, 3440, 4085, 4085,
        6250, 6250, 6250, 6250, 6250, 6250, 6250, 6250, 6250, 6250, 6250, 6250,
        9040, 9000, 9000, 9000,
        12000, 12000, 12000, 12000, 15000, 15000, 15000, 15000,
        20000, 20000, 20000, 20000, 25000, 25000, 25000, 25000,
        30000, 30000, 30000, 30000, 35000, 35000, 35000, 35000,
        40000, 40000, 40000, 40000
    ]

    return {
        "names": gov_tier_names, "satin": gov_costs_satin, "threads": gov_costs_threads,
        "vision": gov_costs_vision, "deltas": gov_stat_deltas, "set_bonuses": gov_set_bonuses,
        "score_deltas": gov_score_deltas
    }

def load_charm_cost_atlas():
    """
    Expands Charms into exact clickable steps:
    - Levels 0..5 are whole levels (indices 0..5).
    - Above Level 5, each level up to 22 is split into 5 sub-steps (5.1, 5.2, 5.3, 5.4, 6, ...).
    """
    base_guides  = [0, 5, 40, 60, 80, 100, 120, 140, 200, 300, 420, 560, 580, 610, 645, 685, 730, 780, 835, 895, 960, 1030, 1105]
    base_designs = [0, 5, 15, 40, 100, 200, 300, 400, 400, 400, 420, 420, 600, 780, 960, 1140, 1320, 1500, 1680, 1860, 2040, 2220, 2400]
    base_deltas  = [0.0, 9.0, 3.0, 4.0, 3.0, 6.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]
    base_scores  = [0, 625, 1250, 3125, 8750, 11250, 12500, 12500, 13000, 14000, 15000, 16000, 18000, 21000, 24000, 27000, 30000, 33000, 36000, 39000, 42000, 45000, 48000]

    names, guides, designs, deltas, scores = [], [], [], [], []

    for lvl in range(6):  # Levels 0 through 5 (whole steps)
        names.append(f"Lv {lvl}")
        guides.append(base_guides[lvl])
        designs.append(base_designs[lvl])
        deltas.append(base_deltas[lvl])
        scores.append(base_scores[lvl])

    for target_lvl in range(6, 23):  # Levels 6 through 22 (split into 5ths)
        g_step = base_guides[target_lvl] / 5.0
        d_step = base_designs[target_lvl] / 5.0
        s_step = base_deltas[target_lvl] / 5.0
        sc_step = base_scores[target_lvl] / 5.0
        for sub in range(1, 6):
            label = f"Lv {target_lvl}" if sub == 5 else f"Lv {target_lvl - 1}.{sub}"
            names.append(label)
            guides.append(int(round(g_step)))
            designs.append(int(round(d_step)))
            deltas.append(s_step)
            scores.append(int(round(sc_step)))

    return {"names": names, "guides": guides, "designs": designs, "deltas": deltas, "scores": scores}



def get_hero_gear_stat(tier, level):
    """Calculates Hero Gear stat percentage by tier and enhance level."""
    if tier == "Epic":
        return 0.09 + (min(level, 80) * 0.0021)
    elif tier == "Mythic":
        return 0.15 + (min(level, 100) * 0.0035)
    elif tier == "Red":
        if level <= 100:
            return 0.50
        return 0.50 + (min(level, 200) - 100) * 0.005
    return 0.0

def calculate_hero_gear_xp_cost(current_level):
    """Simulates XP progression curve derived from gear.xlsx metadata."""
    if current_level >= 200:
        return 9999999
    return int(10 + (current_level * 5) + ((current_level ** 1.5) * 0.25))

# =========================================================================
# --- FIXED JSON PROFILE MANAGER (ARMY PROFILES + FULL UPGRADE INVENTORY) ---
# =========================================================================
STAT_CODES = ["ia", "id", "il", "ih", "ca", "cd", "cl", "ch", "aa", "ad", "al", "ah"]

def _army_key_map(prefix, is_wave=False, wave_idx=0):
    """Exact widget key mapping for Garrison vs. Wave slots (fixes troop load mismatch)."""
    if is_wave:
        suf = f"_{wave_idx}"
        km = {
            'tier': f"{prefix}_wtier{suf}", 'tg': f"{prefix}_wtg{suf}",
            'style': f"{prefix}_wstyle{suf}", 'inf': f"{prefix}_winf{suf}",
            'cav': f"{prefix}_wcav{suf}", 'arc': f"{prefix}_warc{suf}",
            'cap': f"{prefix}_wcap{suf}",
            'l1': f"{prefix}_wl1{suf}", 'w1': f"{prefix}_ww1{suf}",
            'l2': f"{prefix}_wl2{suf}", 'w2': f"{prefix}_ww2{suf}",
            'l3': f"{prefix}_wl3{suf}", 'w3': f"{prefix}_ww3{suf}",
            's1': f"{prefix}_ws1{suf}", 's2': f"{prefix}_ws2{suf}",
            's3': f"{prefix}_ws3{suf}", 's4': f"{prefix}_ws4{suf}",
        }
        for s in STAT_CODES:
            km[s] = f"{prefix}_{s}{suf}"
    else:
        km = {
            'tier': f"{prefix}_gtier", 'tg': f"{prefix}_gtg",
            'style': f"{prefix}_g_style", 'inf': f"{prefix}_gi",
            'cav': f"{prefix}_gc", 'arc': f"{prefix}_ga",
            'cap': f"{prefix}_gtot",
            'l1': f"{prefix}_gl1", 'w1': f"{prefix}_gw1",
            'l2': f"{prefix}_gl2", 'w2': f"{prefix}_gw2",
            'l3': f"{prefix}_gl3", 'w3': f"{prefix}_gw3",
            's1': f"{prefix}_gs1", 's2': f"{prefix}_gs2",
            's3': f"{prefix}_gs3", 's4': f"{prefix}_gs4",
        }
        for s in STAT_CODES:
            km[s] = f"{prefix}_g{s}"
    return km

def export_army_to_json(prefix, is_wave=False, wave_idx=0):
    """Packages a specific army slot into a standardized JSON string."""
    km = _army_key_map(prefix, is_wave, wave_idx)
    defaults = {
        'tier': 10, 'tg': 5, 'style': "Raw Counts",
        'inf': 600000 if is_wave else 1500000,
        'cav': 200000 if is_wave else 500000,
        'arc': 200000 if is_wave else 800000,
        'cap': 1000000 if is_wave else 2800000,
        'l1': "None", 'w1': 10, 'l2': "None", 'w2': 10, 'l3': "None", 'w3': 10,
        's1': "None", 's2': "None", 's3': "None", 's4': "None"
    }
    preset = {}
    for k, widget_key in km.items():
        if k in STAT_CODES:
            preset[k] = float(st.session_state.get(widget_key, 1000.0))
        elif k in ['tier', 'tg', 'inf', 'cav', 'arc', 'cap', 'w1', 'w2', 'w3']:
            preset[k] = int(st.session_state.get(widget_key, defaults[k]))
        else:
            preset[k] = st.session_state.get(widget_key, defaults[k])
    return json.dumps(preset, indent=4)

def import_army_from_json(json_str, target_prefix, is_wave=False, wave_idx=0):
    """Maps a standardized JSON string into the exact target widget keys with strict type casting."""
    try:
        preset = json.loads(json_str)
        km = _army_key_map(target_prefix, is_wave, wave_idx)
        int_fields = {'tier', 'tg', 'inf', 'cav', 'arc', 'cap', 'w1', 'w2', 'w3'}

        for generic_key, val in preset.items():
            if generic_key not in km:
                continue
            target_key = km[generic_key]
            if generic_key in STAT_CODES:
                st.session_state[target_key] = float(val)
            elif generic_key in int_fields:
                st.session_state[target_key] = int(round(float(val)))
            elif generic_key == 'style':
                # Normalize style string between Garrison ("Capacity + Ratios") and Wave ("Rally Size + Ratios")
                if val == "Raw Counts":
                    st.session_state[target_key] = "Raw Counts"
                else:
                    st.session_state[target_key] = "Rally Size + Ratios" if is_wave else "Capacity + Ratios"
            else:
                st.session_state[target_key] = val
        return True
    except Exception:
        return False

# --- MASTER UPGRADE INVENTORY (HERO GEAR + CHARMS + GOVERNOR GEAR) ---
HERO_GEAR_SLOTS = [
    ("inf", "helm"), ("inf", "gloves"), ("inf", "chest"), ("inf", "boots"),
    ("cav", "helm"), ("cav", "gloves"), ("cav", "chest"), ("cav", "boots"),
    ("arc", "helm"), ("arc", "gloves"), ("arc", "chest"), ("arc", "boots"),
]

def export_inventory_to_json():
    """Saves all Hero Gear, Charms, Governor Gear, and upgrade materials into one JSON file."""
    inv = {
        "hero_roster": st.session_state.get("hero_roster", {}),
        "hero_gear_slots": {},
        "hero_gear_materials": {
            "g_xp_green": int(st.session_state.get("g_xp_green", 50)),
            "g_xp_purple": int(st.session_state.get("g_xp_purple", 15)),
            "g_xp_com": int(st.session_state.get("g_xp_com", 20)),
            "g_xp_uncom": int(st.session_state.get("g_xp_uncom", 10)),
            "g_xp_rare": int(st.session_state.get("g_xp_rare", 5)),
            "g_xp_epic": int(st.session_state.get("g_xp_epic", 2)),
            "g_inv_hammers": int(st.session_state.get("g_inv_hammers", 350)),
            "g_inv_mithril": int(st.session_state.get("g_inv_mithril", 15)),
            "g_inv_pieces": int(st.session_state.get("g_inv_pieces", 4)),
        },
        "charms_slots": {
            "inf": [int(st.session_state.get(f"ch_inf_{i}", 5)) for i in range(6)],
            "cav": [int(st.session_state.get(f"ch_cav_{i}", 4)) for i in range(6)],
            "arc": [int(st.session_state.get(f"ch_arc_{i}", 4)) for i in range(6)],
        },
        "charms_materials": {
            "ch_inv_guides": int(st.session_state.get("ch_inv_guides", 2500)),
            "ch_inv_designs": int(st.session_state.get("ch_inv_designs", 300)),
        },
        "gov_gear_slots": {
            "inf": [int(st.session_state.get("gv_inf_0", 0)), int(st.session_state.get("gv_inf_1", 0))],
            "cav": [int(st.session_state.get("gv_cav_0", 0)), int(st.session_state.get("gv_cav_1", 0))],
            "arc": [int(st.session_state.get("gv_arc_0", 0)), int(st.session_state.get("gv_arc_1", 0))],
        },
        "gov_gear_materials": {
            "gv_inv_satin": int(st.session_state.get("gv_inv_satin", 25000)),
            "gv_inv_threads": int(st.session_state.get("gv_inv_threads", 1200)),
            "gv_inv_vision": int(st.session_state.get("gv_inv_vision", 250)),
        }
    }
    for troop, slot in HERO_GEAR_SLOTS:
        kp = f"g_{troop}_{slot}"
        inv["hero_gear_slots"][kp] = {
            "t": st.session_state.get(f"{kp}_t", "Mythic"),
            "l": int(st.session_state.get(f"{kp}_l", 60)),
            "m": int(st.session_state.get(f"{kp}_m", 1)),
        }
    return json.dumps(inv, indent=4)

def import_inventory_from_json(json_str):
    """Restores all Hero Gear, Charms, Governor Gear, and upgrade materials from JSON."""
    try:
        inv = json.loads(json_str)
        for kp, vals in inv.get("hero_gear_slots", {}).items():
            if "t" in vals: st.session_state[f"{kp}_t"] = str(vals["t"])
            if "l" in vals: st.session_state[f"{kp}_l"] = int(vals["l"])
            if "m" in vals: st.session_state[f"{kp}_m"] = int(vals["m"])

        for k, v in inv.get("hero_gear_materials", {}).items():
            st.session_state[k] = int(v)

        for troop, levels in inv.get("charms_slots", {}).items():
            for i, lvl in enumerate(levels[:6]):
                st.session_state[f"ch_{troop}_{i}"] = int(lvl)

        for k, v in inv.get("charms_materials", {}).items():
            st.session_state[k] = int(v)

        for troop, levels in inv.get("gov_gear_slots", {}).items():
            for i, lvl in enumerate(levels[:2]):
                st.session_state[f"gv_{troop}_{i}"] = int(lvl)

        for k, v in inv.get("gov_gear_materials", {}).items():
            st.session_state[k] = int(v)

        if "hero_roster" in inv and isinstance(inv["hero_roster"], dict):
            st.session_state["hero_roster"] = inv["hero_roster"]

        return True
    except Exception:
        return False

# =========================================================================
# --- DIRECT 1-CLICK STATE SYNC CALLBACKS (REPLACES BROKEN CLIPBOARD) ---
# =========================================================================
SYNC_KEYS = [
    'waves_cnt', 'gtier', 'gtg', 'g_style', 'gi', 'gc', 'ga', 'gtot',
    'gl1', 'gw1', 'gl2', 'gw2', 'gl3', 'gw3', 'gs1', 'gs2', 'gs3', 'gs4',
    'gia', 'gid', 'gil', 'gih', 'gca', 'gcd', 'gcl', 'gch', 'gaa', 'gad', 'gal', 'gah'
]
for _i in range(5):
    SYNC_KEYS.extend([
        f'wtier_{_i}', f'wtg_{_i}', f'wstyle_{_i}', f'winf_{_i}', f'wcav_{_i}', f'warc_{_i}', f'wcap_{_i}',
        f'wl1_{_i}', f'ww1_{_i}', f'wl2_{_i}', f'ww2_{_i}', f'wl3_{_i}', f'ww3_{_i}',
        f'ws1_{_i}', f'ws2_{_i}', f'ws3_{_i}', f'ws4_{_i}',
        f'ia_{_i}', f'id_{_i}', f'il_{_i}', f'ih_{_i}',
        f'ca_{_i}', f'cd_{_i}', f'cl_{_i}', f'ch_{_i}',
        f'aa_{_i}', f'ad_{_i}', f'al_{_i}', f'ah_{_i}'
    ])

def sync_tab_to_tab_cb(src_prefix, dst_prefix, msg):
    """Copies entire multi-rally setup directly between Battle Sim ('s') and Stat ROI ('r')."""
    for k in SYNC_KEYS:
        src_k = f"{src_prefix}_{k}"
        if src_k in st.session_state:
            st.session_state[f"{dst_prefix}_{k}"] = st.session_state[src_k]
    st.session_state["sync_notice"] = msg

def sync_battle_to_upgrades_cb(role_mode, g_troops, w1_troops):
    """
    Copies Battle Sim (Wave 1 + Garrison) directly into Hero Gear / Charms / Gov Gear tabs.
    Runs as an on_click callback BEFORE widgets instantiate, preventing Streamlit state conflicts.
    """
    st.session_state["g_opt_role"] = role_mode

    w1_data = {
        "troops": [int(w1_troops[0]), int(w1_troops[1]), int(w1_troops[2])],
        "tier": int(st.session_state.get("s_wtier_0", 10)),
        "tg": int(st.session_state.get("s_wtg_0", 5)),
        "leads": [st.session_state.get("s_wl1_0", "None"), st.session_state.get("s_wl2_0", "None"), st.session_state.get("s_wl3_0", "None")],
        "widgets": [int(st.session_state.get("s_ww1_0", 10)), int(st.session_state.get("s_ww2_0", 10)), int(st.session_state.get("s_ww3_0", 10))],
        "joiners": [st.session_state.get(f"s_ws{j}_0", "None") for j in range(1, 5)],
        "stats": {s: float(st.session_state.get(f"s_{s}_0", 1000.0)) for s in STAT_CODES},
    }
    g_data = {
        "troops": [int(g_troops[0]), int(g_troops[1]), int(g_troops[2])],
        "tier": int(st.session_state.get("s_gtier", 11)),
        "tg": int(st.session_state.get("s_gtg", 5)),
        "leads": [st.session_state.get("s_gl1", "None"), st.session_state.get("s_gl2", "None"), st.session_state.get("s_gl3", "None")],
        "widgets": [int(st.session_state.get("s_gw1", 10)), int(st.session_state.get("s_gw2", 10)), int(st.session_state.get("s_gw3", 10))],
        "joiners": [st.session_state.get(f"s_gs{j}", "None") for j in range(1, 5)],
        "stats": {s: float(st.session_state.get(f"s_g{s}", 850.0)) for s in STAT_CODES},
    }

    my_src = w1_data if role_mode == "Rally Attacker" else g_data
    opp_src = g_data if role_mode == "Rally Attacker" else w1_data

    for side_key, src in [("my", my_src), ("opp", opp_src)]:
        st.session_state[f"g_{side_key}_inf"] = src["troops"][0]
        st.session_state[f"g_{side_key}_cav"] = src["troops"][1]
        st.session_state[f"g_{side_key}_arc"] = src["troops"][2]
        st.session_state[f"g_{side_key}_tier"] = src["tier"]
        st.session_state[f"g_{side_key}_tg"] = src["tg"]
        for idx_h in range(3):
            st.session_state[f"g_{side_key}_h{idx_h+1}"] = src["leads"][idx_h]
            st.session_state[f"g_{side_key}_w{idx_h+1}"] = src["widgets"][idx_h]
        for idx_j in range(4):
            st.session_state[f"g_{side_key}_j{idx_j+1}"] = src["joiners"][idx_j]
        for s_code, s_val in src["stats"].items():
            st.session_state[f"g_{side_key}_{s_code}"] = s_val

    w1_rep = bool(st.session_state.get("s_w1_from_report", True))
    g_rep = bool(st.session_state.get("s_g_from_report", True))
    st.session_state["g_my_from_report"] = w1_rep if role_mode == "Rally Attacker" else g_rep
    st.session_state["g_opp_from_report"] = g_rep if role_mode == "Rally Attacker" else w1_rep

    st.session_state["sync_notice"] = (
        f"✅ Synced Battle Sim ➔ Hero Gear, Charms & Gov Gear tabs "
        f"(Role: {role_mode} | You = {'Wave 1' if role_mode == 'Rally Attacker' else 'Garrison'})."
    )

# =========================================================================
# --- SECURITY GATEWAY & PAGE SETUP ---
# =========================================================================
SECRET_PASSCODE = "Frank_BattleSimulator"

st.set_page_config(page_title="FRANK-Optimizer Master Suite", layout="wide")
st.title("FRANK-Optimizer: Kingshot Battle Simulator and Optimizer")
st.caption("Centralised Combat Logistics & Battle Math Matrix.")

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = True
    st.session_state["joiner_filter_enabled"] = True

if not st.session_state["authenticated"]:
    st.title("🔒 Security Access Required")
    user_input = st.text_input("Enter Alliance Passcode:", type="password")
    if st.button("Unlock Command Suite"):
        if user_input == SECRET_PASSCODE:
            st.session_state["authenticated"] = True
            st.session_state["joiner_filter_enabled"] = True
            st.rerun()
        else:
            st.error("Invalid passcode. Access denied.")
else:
    # =========================================================================
    # --- MASTER MODULE CORE CONFIGURATIONS ---
    # =========================================================================
    hero_db = load_hero_db()
    hero_list = ["None"] + sorted(list(hero_db.keys()))

    infantry_heroes = ["None"] + sorted(["Eric", "Zoe", "Amadeus", "Helga", "Howard", "Alcar", "Long Fei", "Triton", "Charles"])
    cavalry_heroes  = ["None"] + sorted(["Gordon", "Fahd", "Chenko", "Petra", "Hilde", "Jabel", "Margot", "Thrud", "Sophie", "Ava"])
    archer_heroes   = ["None"] + sorted(["Jaegar", "Marlin", "Saul", "Yaenwoo", "Amane", "Quinn", "Rosa", "Vivian", "Yang", "Wee & Woo"])


    # =========================================================================
    # --- SIDEBAR: ENGINE, ARMY PROFILES, FULL INVENTORY & OCR ---
    # =========================================================================
    st.sidebar.markdown("## ⚙️ Calculation Engine Controls")
    filter_duplicates = st.sidebar.toggle(
        "Condense Support Permanent Pools",
        value=True,
        help="Filters redundant support variants (e.g. keeping only Howard to represent identical Fahd/Quinn math loops)."
    )

    if filter_duplicates:
        joiner_pool_defaults = ["Howard", "Chenko", "Gordon", "Amane"]
    else:
        joiner_pool_defaults = [h for h in hero_list if h != "None" and not hero_db[h].get('widget', {}).get('has_widget', True)]
        if not joiner_pool_defaults:
            joiner_pool_defaults = ["Gordon", "Fahd", "Chenko", "Yaenwoo", "Howard", "Quinn", "Amane"]

    # --- 1. ARMY PROFILE SAVE / LOAD ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💾 Army Profile Manager")

    io_tab = st.sidebar.selectbox("Target UI Tab", ["Battle Sim & Optimizer", "Stat ROI Engine"])
    io_prefix = "s" if io_tab == "Battle Sim & Optimizer" else "r"

    io_target = st.sidebar.selectbox("Target Slot", ["Garrison", "Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 5"])
    is_w = io_target != "Garrison"
    w_idx = int(io_target.split(" ")[1]) - 1 if is_w else 0

    st.sidebar.download_button(
        label=f"⬇️ Save {io_target} Profile (.json)",
        data=export_army_to_json(io_prefix, is_w, w_idx),
        file_name=f"{io_target.replace(' ', '_').lower()}_profile.json",
        mime="application/json",
        use_container_width=True
    )

    uploaded_file = st.sidebar.file_uploader("Load Saved Army Profile (.json)", type="json", key="army_profile_uploader")
    if uploaded_file is not None:
        if st.sidebar.button(f"⬆️ Load into {io_target}", type="primary", use_container_width=True):
            file_content = uploaded_file.getvalue().decode("utf-8")
            if import_army_from_json(file_content, io_prefix, is_w, w_idx):
                st.sidebar.success(f"Loaded into {io_tab} ➔ {io_target}!")
                st.rerun()
            else:
                st.sidebar.error("Failed to parse the uploaded army profile.")

    # --- 2. MASTER UPGRADE INVENTORY SAVE / LOAD (HERO GEAR + CHARMS + GOV GEAR) ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎒 Master Upgrade Inventory")
    st.sidebar.caption("Saves/loads all Hero Gear, Charms, Governor Gear, and stockpiled materials in one file.")

    st.sidebar.download_button(
        label="⬇️ Save All Gear/Charms/Gov (.json)",
        data=export_inventory_to_json(),
        file_name="kingshot_master_inventory.json",
        mime="application/json",
        use_container_width=True
    )

    inv_upload = st.sidebar.file_uploader("Load Master Inventory (.json)", type="json", key="master_inv_uploader")
    if inv_upload is not None:
        if st.sidebar.button("⬆️ Load All Gear/Charms/Gov", type="primary", use_container_width=True):
            inv_content = inv_upload.getvalue().decode("utf-8")
            if import_inventory_from_json(inv_content):
                st.sidebar.success("All Hero Gear, Charms, and Governor Gear loaded!")
                st.rerun()
            else:
                st.sidebar.error("Failed to parse the inventory JSON file.")

    # --- 3. AUTO-SCAN BATTLE REPORT ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📸 Dual-Column Battle Scanner")

    slot_options = ["None", "Garrison", "Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 5", "Bear Trap"]
    left_mapping = st.sidebar.selectbox("Assign LEFT Side To:", slot_options, index=2)
    right_mapping = st.sidebar.selectbox("Assign RIGHT Side To:", slot_options, index=1)

    ocr_upload = st.sidebar.file_uploader("Upload Screenshot", type=["png", "jpg", "jpeg"], key="dual_ocr_uploader")
    if ocr_upload is not None:
        if st.sidebar.button("Extract Data Columns", use_container_width=True, type="primary"):
            with st.spinner("Neural Engine mapping image rows..."):
                left_stats_found, right_stats_found = scan_battle_report_side_by_side(ocr_upload)

                def inject_side_data(scanned_pool, assignment_label):
                    if assignment_label == "None" or not scanned_pool:
                        return 0
                    if assignment_label == "Bear Trap":
                        count = 0
                        for k, v in scanned_pool.items():
                            if k in ("ia", "il", "ca", "cl", "aa", "al"):
                                st.session_state[f"bt_{k}"] = float(v)
                                count += 1
                        return count

                    is_wave = assignment_label.startswith("Wave")
                    wave_idx = int(assignment_label.split(" ")[1]) - 1 if is_wave else 0
                    stat_mid = "" if is_wave else "g"
                    suffix = f"_{wave_idx}" if is_wave else ""

                    count = 0
                    for k, v in scanned_pool.items():
                        for pref in ['s', 'r']:
                            st.session_state[f"{pref}_{stat_mid}{k}{suffix}"] = float(v)
                        count += 1
                    return count

                l_count = inject_side_data(left_stats_found, left_mapping)
                r_count = inject_side_data(right_stats_found, right_mapping)

                if l_count > 0 or r_count > 0:
                    st.sidebar.success(f"Mapped: {left_mapping} ({l_count}) | {right_mapping} ({r_count})")
                    st.rerun()
                else:
                    st.sidebar.error("OCR ran, but failed to separate text nodes cleanly.")

    if st.sidebar.button("Lock Command Suite"):
        st.session_state["authenticated"] = False
        st.rerun()

    # Display global sync toast if triggered by callback
    if "sync_notice" in st.session_state:
        st.success(st.session_state.pop("sync_notice"))

    # =========================================================================
    # --- CONSOLIDATED 6-TAB LAYOUT (SIM + OPTIMIZER MERGED) ---
    # =========================================================================
    tab_sim, tab_bear, tab_store, tab_gear, tab_charms, tab_gov, tab_manual = st.tabs([
        "⚔️ Battle Sim & Optimizer",
        "🐻 Bear Trap Optimizer",
        "🏪 Store & Purchase Prioritizer",
        "🛡️ Hero Gear Optimizer",
        "⚡ Charm Optimizer",
        "👑 Governor Gear Optimizer",
        "📖 User Manual"
    ])

    # =========================================================================
    # --- TAB 1: UNIFIED MULTI-RALLY SIMULATOR & OPTIMIZER ---
    # =========================================================================
    with tab_sim:
        st.header("⚔️ Multi-Rally Simulator & Tactical Optimizer")

                # --- MY HERO ROSTER (STARS + SUB-TIER + WIDGET LVL, SAVED IN MASTER INVENTORY) ---
        mythic_leads = [h for h in sorted(hero_db.keys()) if hero_db[h].get("widget", {}).get("has_widget", False)]
        if "hero_roster" not in st.session_state:
            st.session_state["hero_roster"] = {h: {"stars": 5, "sub": 0, "widget": 10} for h in mythic_leads}

        def get_roster_hero(h_name, fallback_w=10):
            rec = st.session_state["hero_roster"].get(h_name, {"stars": 5, "sub": 0, "widget": fallback_w})
            return (int(rec.get("stars", 5)), int(rec.get("sub", 0))), int(rec.get("widget", fallback_w))

        with st.expander("🦸 My Hero Roster (Stars & Widget Levels — Saved in Master Inventory)", expanded=False):
            st.caption("Set your owned Mythic heroes' Star Level, Sub-Tier (0–5 segments), and Widget Level (0–10). Used for Lead Hero Sweeps in Tab 1 and Role Swaps in Tab 2.")
            cls_lbl = {0: "Infantry", 1: "Cavalry", 2: "Archer"}
            roster_rows = []
            for h in mythic_leads:
                rec = st.session_state["hero_roster"].get(h, {"stars": 5, "sub": 0, "widget": 10})
                _, exp_p, wid_p = get_hero_card_bonuses(h, rec["stars"], rec["sub"], rec["widget"], hero_db)
                roster_rows.append({
                    "Hero": h,
                    "Class": cls_lbl[hero_db[h]["troop_class"]],
                    "Stars": int(rec["stars"]),
                    "Sub-Tier (0-5)": int(rec["sub"]),
                    "Widget": int(rec["widget"]),
                    "Exp Atk/Def %": round(exp_p, 1),
                    "Widget HP/Leth %": round(wid_p, 1),
                })
            edited_roster = st.data_editor(
                pd.DataFrame(roster_rows),
                column_config={
                    "Hero": st.column_config.TextColumn(disabled=True),
                    "Class": st.column_config.TextColumn(disabled=True),
                    "Stars": st.column_config.NumberColumn(min_value=0, max_value=5, step=1),
                    "Sub-Tier (0-5)": st.column_config.NumberColumn(min_value=0, max_value=5, step=1),
                    "Widget": st.column_config.NumberColumn(min_value=0, max_value=10, step=1),
                    "Exp Atk/Def %": st.column_config.NumberColumn(disabled=True, format="%.1f%%"),
                    "Widget HP/Leth %": st.column_config.NumberColumn(disabled=True, format="%.1f%%"),
                },
                hide_index=True, use_container_width=True, key="hero_roster_editor"
            )


            for _, row in edited_roster.iterrows():
                st.session_state["hero_roster"][row["Hero"]] = {
                    "stars": int(row["Stars"]),
                    "sub": int(row["Sub-Tier (0-5)"]),
                    "widget": int(row["Widget"]),
                }


        # --- TOP OPTIMIZATION MODE SELECTOR ---
        opt_col1, opt_col2 = st.columns([2, 1])
        with opt_col1:
            sim_opt_target = st.selectbox(
                "Optimization Target (Always runs Baseline first, then solves Optimal below)",
                [
                    "None (Baseline Sim Only)",
                    "Garrison: Troop Ratios",
                    "Garrison: Supporter Heroes",
                    "Garrison: Lead Heroes",
                    "Wave 1: Troop Ratios",
                    "Wave 1: Supporter Heroes",
                    "Wave 1: Lead Heroes"
                ],

                key="s_opt_target"
            )
        with opt_col2:
            if sim_opt_target != "None (Baseline Sim Only)":
                s_opt_mc = st.number_input("Grid Search MC Runs / Combo", min_value=10, max_value=300, value=40, step=10, key="s_opt_mc")
            else:
                s_opt_mc = 40

        sim_main, sim_side = st.columns([2, 1])

        with sim_side:
            st.subheader("Garrison Target Defenses")
            s_gc1, s_gc2 = st.columns(2)
            s_g_tier = s_gc1.selectbox("Garrison Troop Tier", range(1, 12), index=10, key="s_gtier")
            s_g_tg = s_gc2.selectbox("Garrison Troop TG Level", range(0, 9), index=5, key="s_gtg")

            s_g_input_style = st.radio("Garrison Troop Input Style", ("Raw Counts", "Capacity + Ratios"), key="s_g_style")
            if s_g_input_style == "Raw Counts":
                s_g_inf = st.number_input("Garrison Infantry Count", value=1500000, step=10000, key="s_gi")
                s_g_cav = st.number_input("Garrison Cavalry Count", value=500000, step=10000, key="s_gc")
                s_g_arc = st.number_input("Garrison Archer Count", value=800000, step=10000, key="s_ga")
                s_g_total_troops = int(s_g_inf + s_g_cav + s_g_arc)
                s_g_valid = True
            else:
                s_g_total_troops = st.number_input("Total Garrison Capacity Target", value=2800000, step=100000, key="s_gtot")
                s_g_df = [{"Class": "Infantry", "Ratio %": 50}, {"Class": "Cavalry", "Ratio %": 20}, {"Class": "Archer", "Ratio %": 30}]
                s_edited_g_df = st.data_editor(
                    s_g_df,
                    column_config={
                        "Class": st.column_config.TextColumn("Class", disabled=True),
                        "Ratio %": st.column_config.NumberColumn("Ratio %", min_value=0, max_value=100, step=1, format="%d%%")
                    },
                    disabled=["Class"], hide_index=True, key="s_g_ratio_editor"
                )
                s_g_total_pct = sum(row["Ratio %"] for row in s_edited_g_df)
                s_g_valid = s_g_total_pct == 100
                if not s_g_valid:
                    st.error(f"❌ Garrison ratios must sum to 100% (Current: {s_g_total_pct}%).")
                s_g_inf = int(s_g_total_troops * (s_edited_g_df[0]["Ratio %"] / 100.0))
                s_g_cav = int(s_g_total_troops * (s_edited_g_df[1]["Ratio %"] / 100.0))
                s_g_arc = int(s_g_total_troops * (s_edited_g_df[2]["Ratio %"] / 100.0))

            with st.expander("Garrison Command Heroes", expanded=(sim_opt_target == "Garrison: Supporter Heroes")):
                s_hc1, s_wc1 = st.columns([3, 1])
                s_g_lead1 = s_hc1.selectbox("Infantry Hero", infantry_heroes, index=infantry_heroes.index("Amadeus") if "Amadeus" in infantry_heroes else 0, key="s_gl1")
                s_g_wid1 = s_wc1.number_input("W1", 0, 10, 10, key="s_gw1")
                s_hc2, s_wc2 = st.columns([3, 1])
                s_g_lead2 = s_hc2.selectbox("Cavalry Hero", cavalry_heroes, index=cavalry_heroes.index("Hilde") if "Hilde" in cavalry_heroes else 0, key="s_gl2")
                s_g_wid2 = s_wc2.number_input("W2", 0, 10, 10, key="s_gw2")
                s_hc3, s_wc3 = st.columns([3, 1])
                s_g_lead3 = s_hc3.selectbox("Archer Hero", archer_heroes, index=archer_heroes.index("Marlin") if "Marlin" in archer_heroes else 0, key="s_gl3")
                s_g_wid3 = s_wc3.number_input("W3", 0, 10, 10, key="s_gw3")
                st.markdown("---")
                s_g_sup1 = st.selectbox("Supporter 1", hero_list, index=0, key="s_gs1")
                s_g_sup2 = st.selectbox("Supporter 2", hero_list, index=0, key="s_gs2")
                s_g_sup3 = st.selectbox("Supporter 3", hero_list, index=0, key="s_gs3")
                s_g_sup4 = st.selectbox("Supporter 4", hero_list, index=0, key="s_gs4")
                s_g_from_report = st.checkbox(
                    "Battle report stats already include these Garrison leads & widgets",
                    value=True, key="s_g_from_report",
                    help="Prevents double-counting widget passives and enables exact stat subtraction/addition when testing other lead heroes."
                )
                if sim_opt_target == "Garrison: Lead Heroes":
                    st.markdown("**Garrison Lead Hero Search Pools**")
                    s_g_lead_inf_pool = st.multiselect("Infantry Leads", [h for h in infantry_heroes if h != "None"], default=[h for h in ["Alcar", "Long Fei", "Zoe", "Eric", "Triton"] if h in infantry_heroes], key="s_gl_inf_pool")
                    s_g_lead_cav_pool = st.multiselect("Cavalry Leads", [h for h in cavalry_heroes if h != "None"], default=[h for h in ["Margot", "Hilde", "Petra", "Sophie", "Thrud"] if h in cavalry_heroes], key="s_gl_cav_pool")
                    s_g_lead_arc_pool = st.multiselect("Archer Leads", [h for h in archer_heroes if h != "None"], default=[h for h in ["Vivian", "Rosa", "Marlin", "Jaegar", "Yang"] if h in archer_heroes], key="s_gl_arc_pool")
                    st.caption(f"Search space: **{len(s_g_lead_inf_pool) * len(s_g_lead_cav_pool) * len(s_g_lead_arc_pool)} lead trios** (uses Stars & Widgets from your Hero Roster).")


                # In sim_side (Garrison):
                if sim_opt_target == "Garrison: Supporter Heroes":
                    pool_choices = [h for h in hero_list if h != "None"]
                    s_g_opt_pool = st.multiselect("Garrison Joiner Search Pool", pool_choices, default=joiner_pool_defaults, key="s_g_opt_pool")
                    n_p = len(s_g_opt_pool)
                    n_combos = math.comb(n_p + 3, 4) if n_p > 0 else 0
                    st.caption(f"Search space: **{n_combos:,} combinations** (auto 2-stage fast search if >150).")


            with st.expander("Garrison Combat Stats Baseline"):
                s_gia = st.number_input("Inf Atk %", value=850.0, key="s_gia")
                s_gid = st.number_input("Inf Def %", value=900.0, key="s_gid")
                s_gil = st.number_input("Inf Let %", value=1100.0, key="s_gil")
                s_gih = st.number_input("Inf HP %", value=1100.0, key="s_gih")
                st.markdown("---")
                s_gca = st.number_input("Cav Atk %", value=800.0, key="s_gca")
                s_gcd = st.number_input("Cav Def %", value=800.0, key="s_gcd")
                s_gcl = st.number_input("Cav Let %", value=1000.0, key="s_gcl")
                s_gch = st.number_input("Cav HP %", value=1000.0, key="s_gch")
                st.markdown("---")
                s_gaa = st.number_input("Arc Atk %", value=850.0, key="s_gaa")
                s_gad = st.number_input("Arc Def %", value=800.0, key="s_gad")
                s_gal = st.number_input("Arc Let %", value=1100.0, key="s_gal")
                s_gah = st.number_input("Arc HP %", value=1000.0, key="s_gah")

        with sim_main:
            s_num_waves = st.number_input("Number of Attacking Waves", min_value=1, max_value=5, value=2, step=1, key="s_waves_cnt")
            s_refill_vec = [0, 0, 0]
            s_refill_cap = True
            if s_num_waves > 1:
                s_refill_mode = st.radio(
                    "Between-Wave Garrison Reinforcements",
                    ["Zero Reinforcements (Synced Hit)", "Small Refill Between Waves"],
                    horizontal=True,
                    key="s_refill_mode"
                )
                if s_refill_mode == "Small Refill Between Waves":
                    rf_c1, rf_c2, rf_c3, rf_c4 = st.columns([1, 1, 1, 1.2])
                    rf_inf = rf_c1.number_input("Refill Inf", min_value=0, value=150000, step=10000, key="s_rf_inf")
                    rf_cav = rf_c2.number_input("Refill Cav", min_value=0, value=0, step=10000, key="s_rf_cav")
                    rf_arc = rf_c3.number_input("Refill Arc", min_value=0, value=0, step=10000, key="s_rf_arc")
                    s_refill_cap = rf_c4.checkbox("Cap at Garrison Max", value=True, key="s_rf_cap", help="Prevents refills from exceeding starting Garrison capacity (fills Inf ➔ Cav ➔ Arc).")
                    s_refill_vec = [int(rf_inf), int(rf_cav), int(rf_arc)]


            s_wave_tabs = st.tabs([f"🌊 Wave {i+1}" for i in range(s_num_waves)])
            s_wave_configs = {}

            for i, tab in enumerate(s_wave_tabs):
                with tab:
                    sw_col1, sw_col2 = st.columns(2)
                    with sw_col1:
                        st.markdown("**Wave Base Metrics**")
                        swc1, swc2 = st.columns(2)
                        sw_tier = swc1.selectbox("Troop Tier", range(1, 12), index=9, key=f"s_wtier_{i}")
                        sw_tg = swc2.selectbox("Troop TG Level", range(0, 9), index=5, key=f"s_wtg_{i}")

                        sw_input_style = st.radio("Troop Input Type", ("Raw Counts", "Rally Size + Ratios"), key=f"s_wstyle_{i}")
                        if sw_input_style == "Raw Counts":
                            sa_inf = st.number_input("Infantry Count", value=600000, step=10000, key=f"s_winf_{i}")
                            sa_cav = st.number_input("Cavalry Count", value=200000, step=10000, key=f"s_wcav_{i}")
                            sa_arc = st.number_input("Archer Count", value=200000, step=10000, key=f"s_warc_{i}")
                            sa_total_capacity = int(sa_inf + sa_cav + sa_arc)
                            st.session_state[f"s_wvalid_{i}"] = True
                        else:
                            sa_total_capacity = st.number_input("Rally Size Capacity Limit", value=1000000, step=50000, key=f"s_wcap_{i}")
                            sw_df = [{"Class": "Infantry", "Ratio %": 60}, {"Class": "Cavalry", "Ratio %": 20}, {"Class": "Archer", "Ratio %": 20}]
                            s_edited_w_df = st.data_editor(
                                sw_df,
                                column_config={
                                    "Class": st.column_config.TextColumn("Class", disabled=True),
                                    "Ratio %": st.column_config.NumberColumn("Ratio %", min_value=0, max_value=100, step=1, format="%d%%")
                                },
                                disabled=["Class"], hide_index=True, key=f"s_w_ratio_editor_{i}"
                            )
                            sw_total_pct = sum(row["Ratio %"] for row in s_edited_w_df)
                            st.session_state[f"s_wvalid_{i}"] = sw_total_pct == 100
                            if sw_total_pct != 100:
                                st.error(f"❌ Wave {i+1} ratios must equal 100%.")
                            sa_inf = int(sa_total_capacity * (s_edited_w_df[0]["Ratio %"] / 100.0))
                            sa_cav = int(sa_total_capacity * (s_edited_w_df[1]["Ratio %"] / 100.0))
                            sa_arc = int(sa_total_capacity * (s_edited_w_df[2]["Ratio %"] / 100.0))

                    with sw_col2:
                        st.markdown("**Main Heroes & Joiners**")
                        sahc1, sawc1 = st.columns([3, 1])
                        sa_l1 = sahc1.selectbox("Infantry Hero", infantry_heroes, index=0, key=f"s_wl1_{i}")
                        sa_w1 = sawc1.number_input("Widget 1", 0, 10, 10, key=f"s_ww1_{i}")
                        sahc2, sawc2 = st.columns([3, 1])
                        sa_l2 = sahc2.selectbox("Cavalry Hero", cavalry_heroes, index=0, key=f"s_wl2_{i}")
                        sa_w2 = sawc2.number_input("Widget 2", 0, 10, 10, key=f"s_ww2_{i}")
                        sahc3, sawc3 = st.columns([3, 1])
                        sa_l3 = sahc3.selectbox("Archer Hero", archer_heroes, index=0, key=f"s_wl3_{i}")
                        sa_w3 = sawc3.number_input("Widget 3", 0, 10, 10, key=f"s_ww3_{i}")
                        st.markdown("---")
                        sc1, sc2 = st.columns(2)
                        sa_s1 = sc1.selectbox("Supporter 1", hero_list, index=0, key=f"s_ws1_{i}")
                        sa_s2 = sc2.selectbox("Supporter 2", hero_list, index=0, key=f"s_ws2_{i}")
                        sa_s3 = sc1.selectbox("Supporter 3", hero_list, index=0, key=f"s_ws3_{i}")
                        sa_s4 = sc2.selectbox("Supporter 4", hero_list, index=0, key=f"s_ws4_{i}")

                        if i == 0:
                            s_w1_from_report = st.checkbox(
                                "Battle report stats already include these Wave 1 leads & widgets",
                                value=True, key="s_w1_from_report"
                            )
                            if sim_opt_target == "Wave 1: Lead Heroes":
                                st.markdown("**Wave 1 Lead Hero Search Pools**")
                                s_w1_lead_inf_pool = st.multiselect("Infantry Leads", [h for h in infantry_heroes if h != "None"], default=[h for h in ["Amadeus", "Alcar", "Zoe", "Long Fei", "Triton"] if h in infantry_heroes], key="s_wl_inf_pool")
                                s_w1_lead_cav_pool = st.multiselect("Cavalry Leads", [h for h in cavalry_heroes if h != "None"], default=[h for h in ["Petra", "Thrud", "Margot", "Sophie", "Hilde"] if h in cavalry_heroes], key="s_wl_cav_pool")
                                s_w1_lead_arc_pool = st.multiselect("Archer Leads", [h for h in archer_heroes if h != "None"], default=[h for h in ["Rosa", "Marlin", "Yang", "Vivian", "Jaegar"] if h in archer_heroes], key="s_wl_arc_pool")
                                st.caption(f"Search space: **{len(s_w1_lead_inf_pool) * len(s_w1_lead_cav_pool) * len(s_w1_lead_arc_pool)} lead trios** (uses Stars & Widgets from your Hero Roster).")


                        # In sim_main (Wave 1, i == 0):
                        if sim_opt_target == "Wave 1: Supporter Heroes" and i == 0:
                            pool_choices = [h for h in hero_list if h != "None"]
                            s_w1_opt_pool = st.multiselect("Wave 1 Joiner Search Pool", pool_choices, default=joiner_pool_defaults, key="s_w1_opt_pool")
                            n_p = len(s_w1_opt_pool)
                            n_combos = math.comb(n_p + 3, 4) if n_p > 0 else 0
                            st.caption(f"Search space: **{n_combos:,} combinations** (auto 2-stage fast search if >150).")


                    with st.expander(f"Wave {i+1} Core Combat Stats Override"):
                        ssc1, ssc2, ssc3 = st.columns(3)
                        with ssc1:
                            sa_inf_atk = st.number_input("Inf Atk %", value=1000.0, key=f"s_ia_{i}")
                            sa_inf_def = st.number_input("Inf Def %", value=800.0, key=f"s_id_{i}")
                            sa_inf_let = st.number_input("Inf Let %", value=1100.0, key=f"s_il_{i}")
                            sa_inf_hp  = st.number_input("Inf HP %", value=900.0, key=f"s_ih_{i}")
                        with ssc2:
                            sa_cav_atk = st.number_input("Cav Atk %", value=900.0, key=f"s_ca_{i}")
                            sa_cav_def = st.number_input("Cav Def %", value=750.0, key=f"s_cd_{i}")
                            sa_cav_let = st.number_input("Cav Let %", value=850.0, key=f"s_cl_{i}")
                            sa_cav_hp  = st.number_input("Cav HP %", value=700.0, key=f"s_ch_{i}")
                        with ssc3:
                            sa_arc_atk = st.number_input("Arc Atk %", value=900.0, key=f"s_aa_{i}")
                            sa_arc_def = st.number_input("Arc Def %", value=700.0, key=f"s_ad_{i}")
                            sa_arc_let = st.number_input("Arc Let %", value=1050.0, key=f"s_al_{i}")
                            sa_arc_hp  = st.number_input("Arc HP %", value=800.0, key=f"s_ah_{i}")

                        s_wave_configs[i] = {
                            "troops": [sa_inf, sa_cav, sa_arc], "capacity": sa_total_capacity,
                            "tier": sw_tier, "tg": sw_tg,
                            "leaders": [sa_l1, sa_l2, sa_l3], "supporters": [sa_s1, sa_s2, sa_s3, sa_s4],
                            "widgets": [sa_w1, sa_w2, sa_w3, 0, 0, 0, 0],
                            "stats": [[sa_inf_atk, sa_inf_def, sa_inf_let, sa_inf_hp], [sa_cav_atk, sa_cav_def, sa_cav_let, sa_cav_hp], [sa_arc_atk, sa_arc_def, sa_arc_let, sa_arc_hp]]
                        }

        # --- 1-CLICK SYNC BAR TO UPGRADE OPTIMIZERS & STAT ROI ---
        st.markdown("---")
        sync_c1, sync_c2, sync_c3 = st.columns(3)
        sync_c1.button(
            "🚀 Send to Gear/Charms/Gov (You = Wave 1)",
            on_click=sync_battle_to_upgrades_cb,
            args=("Rally Attacker", [s_g_inf, s_g_cav, s_g_arc], s_wave_configs[0]["troops"]),
            use_container_width=True
        )
        sync_c2.button(
            "🛡️ Send to Gear/Charms/Gov (You = Garrison)",
            on_click=sync_battle_to_upgrades_cb,
            args=("Garrison Defender", [s_g_inf, s_g_cav, s_g_arc], s_wave_configs[0]["troops"]),
            use_container_width=True
        )
        sync_c3.button(
            "📊 Sync Setup ➔ Stat ROI Tab",
            on_click=sync_tab_to_tab_cb,
            args=("s", "r", "✅ Synced Battle Sim setup into Stat ROI Optimizer tab."),
            use_container_width=True
        )

        st.markdown("---")
        s_runs = st.number_input("Baseline Monte Carlo Iterations", min_value=10, max_value=1000, value=200, step=50, key="s_runs_cnt")
        s_all_waves_valid = all(st.session_state.get(f"s_wvalid_{w_idx}", True) for w_idx in range(s_num_waves))

        run_label = "🚀 Run Baseline Simulation" if sim_opt_target == "None (Baseline Sim Only)" else f"🚀 Run Baseline + Optimize ({sim_opt_target})"

        if s_all_waves_valid and s_g_valid:
            if st.button(run_label, key="s_run_btn", type="primary", use_container_width=True):
                s_g_combat_stats = [[s_gia, s_gid, s_gil, s_gih], [s_gca, s_gcd, s_gcl, s_gch], [s_gaa, s_gad, s_gal, s_gah]]
                s_g_widgets = [s_g_wid1, s_g_wid2, s_g_wid3, 0, 0, 0, 0]
                s_g_sups = [s_g_sup1, s_g_sup2, s_g_sup3, s_g_sup4]

                def build_waves(w1_troops_ov=None, w1_sups_ov=None, w1_leads_ov=None, w1_wids_ov=None, w1_stats_ov=None, w1_inc_wid=None, w1_stars_ov=None, w1_inc_act=None):
                    waves = []
                    for idx_w in range(s_num_waves):
                        wd = s_wave_configs[idx_w]
                        t_tr = w1_troops_ov if (idx_w == 0 and w1_troops_ov is not None) else wd["troops"]
                        t_sp = w1_sups_ov if (idx_w == 0 and w1_sups_ov is not None) else wd["supporters"]
                        t_ld = w1_leads_ov if (idx_w == 0 and w1_leads_ov is not None) else wd["leaders"]
                        t_wd = w1_wids_ov if (idx_w == 0 and w1_wids_ov is not None) else wd["widgets"]
                        t_st = w1_stats_ov if (idx_w == 0 and w1_stats_ov is not None) else np.array(wd["stats"], dtype=float)
                        t_sr = w1_stars_ov if (idx_w == 0 and w1_stars_ov is not None) else [get_roster_hero(h, w)[0][0] for h, w in zip(t_ld, t_wd[:3])]
                        inc_w = (w1_inc_wid if w1_inc_wid is not None else bool(st.session_state.get("s_w1_from_report", True))) if idx_w == 0 else True
                        inc_a = w1_inc_act if (idx_w == 0 and w1_inc_act is not None) else inc_w
                        waves.append(TroopSide(t_tr, t_st, t_ld, t_sp, wd["tier"], wd["tg"], t_wd, stats_include_widgets=inc_w, leader_stars=t_sr, stats_include_active_widgets=inc_a))
                    return waves


                
                def run_waves_sim(w_list, g_obj):
                    """Runs all waves inside a single MC iteration, optionally refilling surviving garrison between waves."""
                    if len(w_list) <= 1 or sum(s_refill_vec) <= 0:
                        return kingshot_multirally_sim2([w.clone() for w in w_list], g_obj.clone())

                    cur_g = g_obj.clone()
                    max_cap = float(np.sum(cur_g.troops))
                    all_logs = []

                    for w_idx_step, w_obj in enumerate(w_list):
                        if float(np.sum(cur_g.troops)) <= 0:
                            # Garrison already zeroed on an earlier wave; remaining wave arrives unopposed
                            all_logs.append({"attacker_surviving": np.array(w_obj.troops, dtype=float)})
                            continue

                        cur_g, step_logs = kingshot_multirally_sim2([w_obj.clone()], cur_g)
                        all_logs.extend(step_logs)

                        # Refill only if garrison survived AND another wave is incoming
                        if w_idx_step < len(w_list) - 1 and float(np.sum(cur_g.troops)) > 0:
                            if s_refill_cap:
                                room = max(0.0, max_cap - float(np.sum(cur_g.troops)))
                                add_vec = np.zeros(3, dtype=float)
                                for idx_t in range(3):
                                    take = min(float(s_refill_vec[idx_t]), room)
                                    add_vec[idx_t] = take
                                    room -= take
                            else:
                                add_vec = np.array(s_refill_vec, dtype=float)
                            cur_g.troops = np.array(cur_g.troops, dtype=float) + add_vec

                    return cur_g, all_logs


                # =============================================================
                # PART A: BASELINE SIMULATION (ALWAYS RUNS FIRST)
                # =============================================================
                with st.spinner("Running Baseline Multi-Rally Simulation..."):
                
                    garrison_setup = TroopSide([s_g_inf, s_g_cav, s_g_arc], np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], s_g_sups, s_g_tier, s_g_tg, s_g_widgets,stats_include_widgets=bool(st.session_state.get("s_g_from_report", True)))
                    rally_waves_input = build_waves()

                    g_surv_total = 0.0
                    g_breakdown_avg = np.zeros(3)
                    w_surv_tracking = {w: 0.0 for w in range(s_num_waves)}
                    w_win_counts = {w: 0 for w in range(s_num_waves)}

                    for run_idx in range(int(s_runs)):
                        np.random.seed(42 + run_idx)
                        final_g, logs = run_waves_sim(rally_waves_input, garrison_setup)
                        g_surv_total += float(np.sum(final_g.troops))
                        g_breakdown_avg += final_g.troops
                        for step_idx, log in enumerate(logs):
                            att_surv = float(np.sum(log['attacker_surviving']))
                            w_surv_tracking[step_idx] += att_surv
                            if att_surv > 0:
                                w_win_counts[step_idx] += 1


                    avg_g_surv = g_surv_total / float(s_runs)
                    avg_g_breakdown = g_breakdown_avg / float(s_runs)
                    avg_att_total_surv = sum(w_surv_tracking.values()) / float(s_runs)

                st.markdown("## 1️⃣ Baseline Results (Current Setup)")
                if avg_g_surv <= 0:
                    st.markdown("### STATUS: <span style='color:red'>GARRISON COMPLETELY BROKEN</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"### STATUS: <span style='color:green'>GARRISON HELD (Avg. {avg_g_surv:,.0f} Total Troops Left)</span>", unsafe_allow_html=True)

                out_col1, out_col2 = st.columns(2)
                with out_col1:
                    st.markdown("#### Final Defense Status")
                    st.table({
                        "Troop Class": ["Infantry", "Cavalry", "Archers", "Total Remaining"],
                        "Remaining (Avg)": [f"{avg_g_breakdown[0]:,.0f}", f"{avg_g_breakdown[1]:,.0f}", f"{avg_g_breakdown[2]:,.0f}", f"{avg_g_surv:,.0f}"]
                    })
                with out_col2:
                    st.markdown("#### Attacker Wave Performance")
                    w_perf_display = []
                    for w_idx in range(s_num_waves):
                        avg_w_surv = w_surv_tracking[w_idx] / float(s_runs)
                        win_pct = (w_win_counts[w_idx] / float(s_runs)) * 100.0
                        w_perf_display.append({
                            "Rally Wave": f"Wave #{w_idx + 1}",
                            "T-Level": f"T{s_wave_configs[w_idx]['tier']} TG{s_wave_configs[w_idx]['tg']}",
                            "Win Rate %": f"{win_pct:.1f}%",
                            "Avg Retained Troops": f"{avg_w_surv:,.0f}"
                        })
                    st.table(w_perf_display)

                                # =============================================================
                # PART B: OPTIMAL SOLUTION (RUNS BELOW BASELINE IF SELECTED)
                # =============================================================
                if sim_opt_target != "None (Baseline Sim Only)":
                    from collections import Counter
                    import altair as alt

                    st.markdown("---")
                    st.markdown(f"## 2️⃣ Optimal Solution ({sim_opt_target})")



                    with st.spinner(f"Sweeping optimal configurations for {sim_opt_target}..."):
                        results_grid = []
                        all_joiner_evals = []
                        ratio_grid = [(i / 10.0, j / 10.0, (10 - i - j) / 10.0) for i in range(11) for j in range(11 - i)]
                        mc_n = int(s_opt_mc)

                        def fmt_combo(c_tuple):
                            counts = Counter(c_tuple)
                            return " + ".join(f"{cnt}× {h}" for h, cnt in counts.most_common())

                        def eval_pair(w_set, g_set, runs_override=None):
                            n_runs = int(runs_override) if runs_override is not None else mc_n
                            gs, ats, g_wins = 0.0, 0.0, 0
                            for run_idx in range(n_runs):
                                np.random.seed(42 + run_idx)
                                fg, lgs = run_waves_sim(w_set, g_set)
                                g_rem = float(np.sum(fg.troops))
                                gs += g_rem
                                ats += sum(float(np.sum(l['attacker_surviving'])) for l in lgs)
                                if g_rem > 0:
                                    g_wins += 1
                            return gs / n_runs, ats / n_runs, (g_wins / float(n_runs)) * 100.0
                        g_inc_w = bool(st.session_state.get("s_g_from_report", True))
                        if sim_opt_target == "Garrison: Troop Ratios":
                            w_set = build_waves()
                            for r in ratio_grid:
                                test_troops = [s_g_total_troops * r[0], s_g_total_troops * r[1], s_g_total_troops * r[2]]
                                g_set = TroopSide(test_troops, np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], s_g_sups, s_g_tier, s_g_tg, s_g_widgets, stats_include_widgets=g_inc_w)
                                ag, aa, gw = eval_pair(w_set, g_set)
                                results_grid.append({
                                    "Configuration": f"Inf: {r[0]*100:.0f}% | Cav: {r[1]*100:.0f}% | Arc: {r[2]*100:.0f}%",
                                    "inf_pct": int(round(r[0] * 100)),
                                    "cav_pct": int(round(r[1] * 100)),
                                    "arc_pct": int(round(r[2] * 100)),
                                    "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                    "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                })

                        elif sim_opt_target == "Garrison: Supporter Heroes":
                            pool = [h for h in st.session_state.get("s_g_opt_pool", joiner_pool_defaults) if h != "None"] or ["None"]
                            combos = list(itertools.combinations_with_replacement(pool, 4))
                            w_set = build_waves()
                            prog = st.progress(0)
                            stat_msg = st.empty()

                            use_two_stage = len(combos) > 150
                            screen_runs = 25 if use_two_stage else mc_n

                            stage1 = []

                            for c_idx, combo in enumerate(combos):
                                g_set = TroopSide([s_g_inf, s_g_cav, s_g_arc], np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], list(combo), s_g_tier, s_g_tg, s_g_widgets, stats_include_widgets=g_inc_w)
                                ag, aa, gw = eval_pair(w_set, g_set, screen_runs)
                                stage1.append((combo, ag, aa, gw))
                                if c_idx % 10 == 0 or c_idx == len(combos) - 1:
                                    prog.progress((c_idx + 1) / float(len(combos)) * (0.75 if use_two_stage else 1.0))
                                    stat_msg.caption(f"Screening {c_idx + 1:,} / {len(combos):,} joiner combos...")

                            all_joiner_evals = stage1
                            if use_two_stage:
                                stage1.sort(key=lambda x: (x[1], -x[2]), reverse=True)
                                finalists = [x[0] for x in stage1[:15]]
                                stat_msg.caption(f"Verifying Top {len(finalists)} finalists at {mc_n} MC runs...")
                                for f_idx, combo in enumerate(finalists):
                                    g_set = TroopSide([s_g_inf, s_g_cav, s_g_arc], np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], list(combo), s_g_tier, s_g_tg, s_g_widgets,stats_include_widgets=g_inc_w)
                                    ag, aa, gw = eval_pair(w_set, g_set, mc_n)
                                    results_grid.append({
                                        "Configuration": fmt_combo(combo), "combo": list(combo),
                                        "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                        "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                    })
                                    prog.progress(0.75 + 0.25 * ((f_idx + 1) / float(len(finalists))))
                            else:
                                for combo, ag, aa, gw in stage1:
                                    results_grid.append({
                                        "Configuration": fmt_combo(combo), "combo": list(combo),
                                        "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                        "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                    })
                            prog.empty()
                            stat_msg.empty()

                        elif sim_opt_target == "Wave 1: Troop Ratios":
                            w1_cap = max(1, s_wave_configs[0]["capacity"])
                            g_set = TroopSide([s_g_inf, s_g_cav, s_g_arc], np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], s_g_sups, s_g_tier, s_g_tg, s_g_widgets, stats_include_widgets=g_inc_w)
                            for r in ratio_grid:
                                test_w1 = [w1_cap * r[0], w1_cap * r[1], w1_cap * r[2]]
                                w_set = build_waves(w1_troops_ov=test_w1)
                                ag, aa, gw = eval_pair(w_set, g_set)
                                results_grid.append({
                                    "Configuration": f"Inf: {r[0]*100:.0f}% | Cav: {r[1]*100:.0f}% | Arc: {r[2]*100:.0f}%",
                                    "inf_pct": int(round(r[0] * 100)),
                                    "cav_pct": int(round(r[1] * 100)),
                                    "arc_pct": int(round(r[2] * 100)),
                                    "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                    "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                })

                        elif sim_opt_target == "Wave 1: Supporter Heroes":
                            pool = [h for h in st.session_state.get("s_w1_opt_pool", joiner_pool_defaults) if h != "None"] or ["None"]
                            combos = list(itertools.combinations_with_replacement(pool, 4))
                            g_set = TroopSide([s_g_inf, s_g_cav, s_g_arc], np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], s_g_sups, s_g_tier, s_g_tg, s_g_widgets, stats_include_widgets=g_inc_w)
                            prog = st.progress(0)
                            stat_msg = st.empty()

                            use_two_stage = len(combos) > 150
                            screen_runs = 25 if use_two_stage else mc_n

                            stage1 = []

                            for c_idx, combo in enumerate(combos):
                                w_set = build_waves(w1_sups_ov=list(combo))
                                ag, aa, gw = eval_pair(w_set, g_set, screen_runs)
                                stage1.append((combo, ag, aa, gw))
                                if c_idx % 10 == 0 or c_idx == len(combos) - 1:
                                    prog.progress((c_idx + 1) / float(len(combos)) * (0.75 if use_two_stage else 1.0))
                                    stat_msg.caption(f"Screening {c_idx + 1:,} / {len(combos):,} joiner combos...")

                            all_joiner_evals = stage1
                            if use_two_stage:
                                stage1.sort(key=lambda x: (x[1], -x[2]), reverse=False)
                                finalists = [x[0] for x in stage1[:15]]
                                stat_msg.caption(f"Verifying Top {len(finalists)} finalists at {mc_n} MC runs...")
                                for f_idx, combo in enumerate(finalists):
                                    w_set = build_waves(w1_sups_ov=list(combo))
                                    ag, aa, gw = eval_pair(w_set, g_set, mc_n)
                                    results_grid.append({
                                        "Configuration": fmt_combo(combo), "combo": list(combo),
                                        "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                        "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                    })
                                    prog.progress(0.75 + 0.25 * ((f_idx + 1) / float(len(finalists))))
                            else:
                                for combo, ag, aa, gw in stage1:
                                    results_grid.append({
                                        "Configuration": fmt_combo(combo), "combo": list(combo),
                                        "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                        "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                    })
                            prog.empty()
                            stat_msg.empty()
                        elif sim_opt_target == "Garrison: Lead Heroes":
                            inf_p = st.session_state.get("s_gl_inf_pool") or [s_g_lead1]
                            cav_p = st.session_state.get("s_gl_cav_pool") or [s_g_lead2]
                            arc_p = st.session_state.get("s_gl_arc_pool") or [s_g_lead3]
                            base_leads = [s_g_lead1, s_g_lead2, s_g_lead3]
                            base_stars = [get_roster_hero(h, w)[0] for h, w in zip(base_leads, [s_g_wid1, s_g_wid2, s_g_wid3])]
                            base_wids = [s_g_wid1, s_g_wid2, s_g_wid3]
                            g_rep_flag = bool(st.session_state.get("s_g_from_report", True))
                            w_set = build_waves()

                            for trio in itertools.product(inf_p, cav_p, arc_p):
                                n_stars, n_wids = [], []
                                for h in trio:
                                    st_tup, w_lvl = get_roster_hero(h, 10)
                                    n_stars.append(st_tup)
                                    n_wids.append(w_lvl)
                                adj_stats = swap_lead_heroes_stats(
                               s_g_combat_stats, base_leads, base_stars, base_wids,
                               list(trio), n_stars, n_wids, hero_db,
                               stats_include_baseline=g_rep_flag, base_scenario='garrison'
                                 )
                                g_set = TroopSide([s_g_inf, s_g_cav, s_g_arc], adj_stats, list(trio), s_g_sups, s_g_tier, s_g_tg, n_wids + [0, 0, 0, 0], stats_include_widgets=True, leader_stars=[s[0] for s in n_stars], stats_include_active_widgets=False)
                                ag, aa, gw = eval_pair(w_set, g_set)
                                lbl = " / ".join(f"{h} ({st_t[0]}★ W{wl})" for h, st_t, wl in zip(trio, n_stars, n_wids))
                                results_grid.append({
                                    "Configuration": lbl, "combo": list(trio),
                                    "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                    "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                })

                        elif sim_opt_target == "Wave 1: Lead Heroes":
                            inf_p = st.session_state.get("s_wl_inf_pool") or [s_wave_configs[0]["leaders"][0]]
                            cav_p = st.session_state.get("s_wl_cav_pool") or [s_wave_configs[0]["leaders"][1]]
                            arc_p = st.session_state.get("s_wl_arc_pool") or [s_wave_configs[0]["leaders"][2]]
                            base_leads = s_wave_configs[0]["leaders"]
                            base_wids = s_wave_configs[0]["widgets"][:3]
                            base_stars = [get_roster_hero(h, w)[0] for h, w in zip(base_leads, base_wids)]
                            w1_rep_flag = bool(st.session_state.get("s_w1_from_report", True))
                            g_set = TroopSide([s_g_inf, s_g_cav, s_g_arc], np.array(s_g_combat_stats), [s_g_lead1, s_g_lead2, s_g_lead3], s_g_sups, s_g_tier, s_g_tg, s_g_widgets, stats_include_widgets=bool(st.session_state.get("s_g_from_report", True)))

                            for trio in itertools.product(inf_p, cav_p, arc_p):
                                n_stars, n_wids = [], []
                                for h in trio:
                                    st_tup, w_lvl = get_roster_hero(h, 10)
                                    n_stars.append(st_tup)
                                    n_wids.append(w_lvl)
                                adj_stats = swap_lead_heroes_stats(
                               s_wave_configs[0]["stats"], base_leads, base_stars, base_wids,
                               list(trio), n_stars, n_wids, hero_db,
                               stats_include_baseline=w1_rep_flag, base_scenario='rally'
                           )
                                w_set = build_waves(w1_leads_ov=list(trio), w1_wids_ov=n_wids + [0, 0, 0, 0], w1_stats_ov=adj_stats, w1_inc_wid=True, w1_stars_ov=[s[0] for s in n_stars], w1_inc_act=False)
                                ag, aa, gw = eval_pair(w_set, g_set)
                                lbl = " / ".join(f"{h} ({st_t[0]}★ W{wl})" for h, st_t, wl in zip(trio, n_stars, n_wids))
                                results_grid.append({
                                    "Configuration": lbl, "combo": list(trio),
                                    "Avg Survivors": ag, "Attacker Retained": aa, "Win Rate": gw,
                                    "Rate": (ag / max(1, s_g_total_troops)) * 100.0
                                })
    

                        
                        is_garrison_opt = sim_opt_target.startswith("Garrison")
                        is_ratio_opt = sim_opt_target.endswith("Troop Ratios")
                        sorted_results = sorted(
                            results_grid,
                            key=lambda x: (x["Avg Survivors"], -x["Attacker Retained"]),
                            reverse=is_garrison_opt
                        )
                        best = sorted_results[0]
                        best_target_win = best["Win Rate"] if is_garrison_opt else (100.0 - best["Win Rate"])
                        win_lbl = "Garrison Win %" if is_garrison_opt else "Attacker Win %"

                        opt_headings = {
                            "Garrison: Troop Ratios": "Top 5 Garrison Troop Ratios",
                            "Wave 1: Troop Ratios": "Top 5 Rally Troop Ratios",
                            "Garrison: Supporter Heroes": "Top 10 Garrison Joiners",
                            "Wave 1: Supporter Heroes": "Top 10 Rally Joiners",
                            "Garrison: Lead Heroes": "Top 10 Garrison Leads",
                            "Wave 1: Lead Heroes": "Top 10 Rally Leads",
                        }
                        board_title = opt_headings.get(sim_opt_target, "Top 10 Lineups")


                        st.success(f"🏆 Best Found: **{best['Configuration']}**")
                        ba1, ba2, ba3 = st.columns(3)
                        ba1.metric(
                            "Garrison Survivors (Baseline ➔ Optimal)",
                            f"{best['Avg Survivors']:,.0f}",
                            f"{best['Avg Survivors'] - avg_g_surv:+,.0f} Troops",
                            delta_color="normal" if is_garrison_opt else "inverse"
                        )
                        ba2.metric(
                            "Attacker Survivors (Baseline ➔ Optimal)",
                            f"{best['Attacker Retained']:,.0f}",
                            f"{best['Attacker Retained'] - avg_att_total_surv:+,.0f} Troops",
                            delta_color="inverse" if is_garrison_opt else "normal"
                        )
                        ba3.metric(f"Optimal {win_lbl}", f"{best_target_win:.1f}%", f"{best['Rate']:.1f}% Garrison Left", delta_color="off")

                        # --- VISUAL 1: TROOP RATIO 2D HEATMAP ---
                        if is_ratio_opt:
                            st.markdown("### 🗺️ Troop Ratio Performance Heatmap")
                            st.caption("Hover any cell for exact Inf / Cav / Arc split and survivor counts. Green = best for your selected side.")
                            hm_rows = []
                            for row in results_grid:
                                t_win = row["Win Rate"] if is_garrison_opt else (100.0 - row["Win Rate"])
                                score_val = (row["Avg Survivors"] - row["Attacker Retained"]) if is_garrison_opt else (row["Attacker Retained"] - row["Avg Survivors"])
                                hm_rows.append({
                                    "Infantry %": row["inf_pct"],
                                    "Cavalry %": row["cav_pct"],
                                    "Archer %": row["arc_pct"],
                                    win_lbl: round(t_win, 1),
                                    "Garrison Left": round(row["Avg Survivors"]),
                                    "Attacker Left": round(row["Attacker Retained"]),
                                    "Score": score_val,
                                })
                            df_hm = pd.DataFrame(hm_rows)
                            use_win_lbl = df_hm[win_lbl].nunique() > 1
                            if use_win_lbl:
                                df_hm["Cell"] = df_hm[win_lbl].map(lambda v: f"{v:.0f}%")
                            else:
                                col_disp = "Garrison Left" if is_garrison_opt else "Attacker Left"
                                df_hm["Cell"] = df_hm[col_disp].map(lambda v: f"{v / 1000.0:.0f}k")

                            base_hm = alt.Chart(df_hm).encode(
                                x=alt.X("Cavalry %:O", title="Cavalry %", sort="ascending"),
                                y=alt.Y("Infantry %:O", title="Infantry %", sort="descending"),
                                tooltip=[
                                    alt.Tooltip("Infantry %:Q", title="Infantry %"),
                                    alt.Tooltip("Cavalry %:Q", title="Cavalry %"),
                                    alt.Tooltip("Archer %:Q", title="Archer %"),
                                    alt.Tooltip(f"{win_lbl}:Q", format=".1f"),
                                    alt.Tooltip("Garrison Left:Q", format=","),
                                    alt.Tooltip("Attacker Left:Q", format=","),
                                ]
                            )
                            rects = base_hm.mark_rect(stroke="#1e1e1e", strokeWidth=1).encode(
                                color=alt.Color(
                                    "Score:Q",
                                    scale=alt.Scale(scheme="redyellowgreen"),
                                    legend=alt.Legend(title="Combat Advantage")
                                )
                            )
                            text_ov = base_hm.mark_text(fontSize=11, fontWeight="bold", color="#111111").encode(text="Cell:N")
                            st.altair_chart((rects + text_ov).properties(height=420), use_container_width=True)

                            st.markdown(f"### 🏆 {board_title}")

                            top_ratio_df = pd.DataFrame([{
                                "Rank": idx_r + 1,
                                "Ratio (Inf / Cav / Arc)": row["Configuration"],
                                win_lbl: round(row["Win Rate"] if is_garrison_opt else (100.0 - row["Win Rate"]), 1),
                                "Garrison Left": f"{row['Avg Survivors']:,.0f} ({row['Rate']:.1f}%)",
                                "Attacker Left": f"{row['Attacker Retained']:,.0f}",
                                "Δ vs Baseline": f"{(row['Avg Survivors'] - avg_g_surv) if is_garrison_opt else (row['Attacker Retained'] - avg_att_total_surv):+,.0f}"
                            } for idx_r, row in enumerate(sorted_results[:5])])
                            st.dataframe(
                                top_ratio_df,
                                column_config={win_lbl: st.column_config.ProgressColumn(win_lbl, format="%.1f%%", min_value=0.0, max_value=100.0)},
                                hide_index=True, use_container_width=True
                            )

                        # --- VISUAL 2: ENHANCED JOINER HERO LEADERBOARD + HERO IMPACT ---
                        else:
                            st.markdown(f"### 🏆 {board_title}")

                            best_net = (best["Avg Survivors"] - best["Attacker Retained"]) if is_garrison_opt else (best["Attacker Retained"] - best["Avg Survivors"])
                            base_net = (avg_g_surv - avg_att_total_surv) if is_garrison_opt else (avg_att_total_surv - avg_g_surv)

                            joiner_rows = []
                            for idx_r, row in enumerate(sorted_results[:10]):
                                t_win = row["Win Rate"] if is_garrison_opt else (100.0 - row["Win Rate"])
                                row_net = (row["Avg Survivors"] - row["Attacker Retained"]) if is_garrison_opt else (row["Attacker Retained"] - row["Avg Survivors"])
                                gap_to_best = row_net - best_net
                                joiner_rows.append({
                                    "Rank": idx_r + 1,
                                    "Lineup": row["Configuration"],
                                    win_lbl: round(t_win, 1),
                                    "Garrison Left": f"{row['Avg Survivors']:,.0f}",
                                    "Attacker Left": f"{row['Attacker Retained']:,.0f}",
                                    "Net Swing vs Baseline": f"{(row_net - base_net):+,.0f}",
                                    "Gap to #1": "Best" if idx_r == 0 else f"{gap_to_best:,.0f}"
                                })
                            st.dataframe(
                                pd.DataFrame(joiner_rows),
                                column_config={win_lbl: st.column_config.ProgressColumn(win_lbl, format="%.1f%%", min_value=0.0, max_value=100.0)},
                                hide_index=True, use_container_width=True
                            )

                            # Individual Hero Impact Summary across the search pool
                            if sim_opt_target.endswith("Supporter Heroes") and all_joiner_evals:
                                st.markdown("### 📊 Individual Joiner Hero Impact")

                                top10_combos = [r["combo"] for r in sorted_results[:10]]
                                hero_stats = []
                                for h in pool:
                                    with_h = [e for e in all_joiner_evals if h in e[0]]
                                    if not with_h:
                                        continue
                                    avg_g_h = float(np.mean([e[1] for e in with_h]))
                                    avg_a_h = float(np.mean([e[2] for e in with_h]))
                                    best_h = max(with_h, key=lambda e: (e[1], -e[2])) if is_garrison_opt else min(with_h, key=lambda e: (e[1], -e[2]))
                                    in_top10 = sum(1 for c in top10_combos if h in c)
                                    in_best = best["combo"].count(h)
                                    hero_stats.append({
                                        "Hero": h,
                                        "Copies in #1": in_best,
                                        "In Top 10": f"{in_top10} / {len(top10_combos)}",
                                        "Avg Garrison Left": round(avg_g_h),
                                        "Avg Attacker Left": round(avg_a_h),
                                        "Best Lineup With Hero": fmt_combo(best_h[0]),
                                        "_sort": avg_g_h if is_garrison_opt else (-avg_g_h + avg_a_h)
                                    })
                                hero_stats.sort(key=lambda x: x["_sort"], reverse=True)
                                df_hero = pd.DataFrame(hero_stats).drop(columns=["_sort"])
                                st.dataframe(df_hero, hide_index=True, use_container_width=True)
        else:
            st.button(run_label, disabled=True, key="s_run_disabled", help="Resolve ratio validation errors to run.")

    # =========================================================================
    # --- TAB 1B: BEAR TRAP OPTIMIZER (RATIO + LEADS + JOINERS) ---
    # =========================================================================
    with tab_bear:
        st.header("🐻 Bear Trap Optimizer")
        st.caption("10-round Bear Trap simulator (5,000 Infantry Bear, zero troop losses). Solves your exact optimal troop ratio, best Lead Hero trio from your Hero Roster, and best 4-Joiner lineup.")

        def pull_w1_to_bear_cb():
            """Copies Wave 1 stats, leads, widgets, tier/TG, and joiners into Bear Trap inputs."""
            w1_t = int(st.session_state.get("s_wtier_0", 10))
            w1_tg = int(st.session_state.get("s_wtg_0", 5))
            for cls_k in ("inf", "cav", "arc"):
                st.session_state[f"bt_tier_{cls_k}"] = w1_t
                st.session_state[f"bt_tg_{cls_k}"] = w1_tg
            st.session_state["bt_l1"] = st.session_state.get("s_wl1_0", "None")
            st.session_state["bt_l2"] = st.session_state.get("s_wl2_0", "None")
            st.session_state["bt_l3"] = st.session_state.get("s_wl3_0", "None")
            st.session_state["bt_w1"] = int(st.session_state.get("s_ww1_0", 0))
            st.session_state["bt_w2"] = int(st.session_state.get("s_ww2_0", 0))
            st.session_state["bt_w3"] = int(st.session_state.get("s_ww3_0", 0))
            for j in range(1, 5):
                st.session_state[f"bt_j{j}"] = st.session_state.get(f"s_ws{j}_0", "None")
            for sc in ("ia", "il", "ca", "cl", "aa", "al"):
                st.session_state[f"bt_{sc}"] = float(st.session_state.get(f"s_{sc}_0", 900.0))
            st.session_state["bt_from_report"] = bool(st.session_state.get("s_w1_from_report", True))
            st.session_state["sync_notice"] = "✅ Pulled Wave 1 stats, heroes & widgets into Bear Trap Optimizer."

            

        bt_top1, bt_top2 = st.columns([2, 1])
        with bt_top1:
            bt_mode = st.selectbox(
                "Optimization Mode",
                [
                    "Optimal Troop Ratio Only",
                    "Optimize Lead Heroes (+ Auto Optimal Ratio)",
                    "Optimize 4 Joiner Heroes"
                ],
                key="bt_mode"
            )
        with bt_top2:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            st.button("📥 Pull Wave 1 Stats & Heroes from Tab 1", on_click=pull_w1_to_bear_cb, use_container_width=True)

        bt_left, bt_right = st.columns([1.3, 1])

        with bt_left:
            st.markdown("#### 🏹 March & Trap Settings")
            bc1, bc2, bc3 = st.columns(3)
            bt_march_size = bc1.number_input("March / Rally Size", min_value=10000, value=150000, step=10000, key="bt_march_size")
            bt_trap_lvl = bc2.selectbox("Trap Enhancement Lv", range(0, 6), index=5, key="bt_trap_lvl", help="Lv 5 = +25% additive Attack.")
            bt_valora = bc3.selectbox("Valora Buff %", [0, 2, 4, 6, 9, 12, 15, 18, 21, 24, 27, 30], index=0, key="bt_valora", help="Hunter Instinct (Lv 0–11): +0% to +30% Bear Hunt Damage Points.")

            st.markdown("#### 📊 Rally Leader Troop Levels & Offensive Stats")
            bs1, bs2, bs3 = st.columns(3)
            with bs1:
                t1, g1 = st.columns(2)
                bt_tier_inf = t1.selectbox("Inf Tier", range(1, 12), index=9, key="bt_tier_inf")
                bt_tg_inf   = g1.selectbox("Inf TG",   range(0, 9),  index=5, key="bt_tg_inf")
                bt_ia = st.number_input("Inf Atk %", value=974.0, key="bt_ia")
                bt_il = st.number_input("Inf Let %", value=686.6, key="bt_il")
            with bs2:
                t2, g2 = st.columns(2)
                bt_tier_cav = t2.selectbox("Cav Tier", range(1, 12), index=9, key="bt_tier_cav")
                bt_tg_cav   = g2.selectbox("Cav TG",   range(0, 9),  index=5, key="bt_tg_cav")
                bt_ca = st.number_input("Cav Atk %", value=825.7, key="bt_ca")
                bt_cl = st.number_input("Cav Let %", value=594.9, key="bt_cl")
            with bs3:
                t3, g3 = st.columns(2)
                bt_tier_arc = t3.selectbox("Arc Tier", range(1, 12), index=9, key="bt_tier_arc")
                bt_tg_arc   = g3.selectbox("Arc TG",   range(0, 9),  index=5, key="bt_tg_arc")
                bt_aa = st.number_input("Arc Atk %", value=916.0, key="bt_aa")
                bt_al = st.number_input("Arc Let %", value=718.4, key="bt_al")

            bt_tier = [bt_tier_inf, bt_tier_cav, bt_tier_arc]
            bt_tg   = [bt_tg_inf,   bt_tg_cav,   bt_tg_arc]


            bt_from_report = st.checkbox(
                "Stats above already include the baseline Lead Heroes & Rally Widgets",
                value=True, key="bt_from_report"
            )

            bt_opt1, bt_opt2 = st.columns(2)
            bt_min_inf = bt_opt1.slider("Minimum Infantry Floor %", 0, 15, 1, step=1, key="bt_min_inf", help="Keeps at least 1% Infantry to avoid edge-case troop-type penalties.")
            bt_mc_runs = bt_opt2.slider("Monte Carlo Precision (Runs)", 20, 400, 100, step=20, key="bt_mc_runs")

        with bt_right:
            st.markdown("#### 🦸 Baseline Leads & Joiners")
            bl1, bw1 = st.columns([3, 1])
            bt_l1 = bl1.selectbox("Infantry Lead", infantry_heroes, index=infantry_heroes.index("Alcar") if "Alcar" in infantry_heroes else 0, key="bt_l1")
            bt_w1 = bw1.number_input("W1", 0, 10, 6, key="bt_w1")
            bl2, bw2 = st.columns([3, 1])
            bt_l2 = bl2.selectbox("Cavalry Lead", cavalry_heroes, index=cavalry_heroes.index("Petra") if "Petra" in cavalry_heroes else 0, key="bt_l2")
            bt_w2 = bw2.number_input("W2", 0, 10, 8, key="bt_w2")
            bl3, bw3 = st.columns([3, 1])
            bt_l3 = bl3.selectbox("Archer Lead", archer_heroes, index=archer_heroes.index("Rosa") if "Rosa" in archer_heroes else 0, key="bt_l3")
            bt_w3 = bw3.number_input("W3", 0, 10, 7, key="bt_w3")

            st.markdown("---")
            bj1, bj2 = st.columns(2)
            bt_j1 = bj1.selectbox("Joiner 1", hero_list, index=hero_list.index("Chenko") if "Chenko" in hero_list else 0, key="bt_j1")
            bt_j2 = bj2.selectbox("Joiner 2", hero_list, index=hero_list.index("Chenko") if "Chenko" in hero_list else 0, key="bt_j2")
            bt_j3 = bj1.selectbox("Joiner 3", hero_list, index=hero_list.index("Amane") if "Amane" in hero_list else 0, key="bt_j3")
            bt_j4 = bj2.selectbox("Joiner 4", hero_list, index=hero_list.index("Amane") if "Amane" in hero_list else 0, key="bt_j4")

            if bt_mode == "Optimize Lead Heroes (+ Auto Optimal Ratio)":
                st.markdown("**Lead Hero Search Pools (Uses Hero Roster Stars & Widgets)**")
                bt_pool_inf = st.multiselect("Infantry Pool", [h for h in infantry_heroes if h != "None"], default=[h for h in ["Amadeus", "Zoe", "Alcar", "Long Fei", "Triton", "Charles"] if h in infantry_heroes], key="bt_pool_inf")
                bt_pool_cav = st.multiselect("Cavalry Pool", [h for h in cavalry_heroes if h != "None"], default=[h for h in ["Petra", "Hilde", "Margot", "Sophie", "Thrud", "Ava"] if h in cavalry_heroes], key="bt_pool_cav")
                bt_pool_arc = st.multiselect("Archer Pool", [h for h in archer_heroes if h != "None"], default=[h for h in ["Marlin", "Rosa", "Vivian", "Yang", "Wee & Woo"] if h in archer_heroes], key="bt_pool_arc")
            elif bt_mode == "Optimize 4 Joiner Heroes":
                st.markdown("**Joiner Search Pool (Skill 1 Only)**")
                default_bt_joiners = [h for h in ["Chenko", "Amane", "Yaenwoo", "Amadeus", "Wee & Woo", "Marlin", "Petra", "Rosa", "Yang", "Ava"] if h in hero_db]
                bt_joiner_pool = st.multiselect("Offensive Joiners", [h for h in hero_list if h != "None"], default=default_bt_joiners, key="bt_joiner_pool")

        st.markdown("---")
        if st.button("🚀 Run Bear Trap Optimizer", type="primary", use_container_width=True, key="bt_run_btn"):
            from collections import Counter

            bt_stats_mat = np.array([
                [bt_ia, 0.0, bt_il, 0.0],
                [bt_ca, 0.0, bt_cl, 0.0],
                [bt_aa, 0.0, bt_al, 0.0]
            ], dtype=float)
            bt_base_leads = [bt_l1, bt_l2, bt_l3]
            bt_base_wids = [bt_w1, bt_w2, bt_w3]
            bt_base_stars = [get_roster_hero(h, w)[0] for h, w in zip(bt_base_leads, bt_base_wids)]
            bt_base_joiners = [bt_j1, bt_j2, bt_j3, bt_j4]

            # 1. Always solve exact Optimal Troop Ratio for the Baseline Heroes
            opt_troops, opt_pcts = optimize_bear_ratio(
                bt_march_size, bt_stats_mat, bt_base_leads, bt_base_joiners,
                tier=bt_tier, tg_level=bt_tg, widget_levels=bt_base_wids,
                leader_stars=[s[0] for s in bt_base_stars],
                stats_include_active_widgets=bt_from_report, trap_lvl=bt_trap_lvl,
                min_inf_pct=bt_min_inf / 100.0, hero_db=hero_db, stats_include_hero_cards=True
            )

            presets = {
                f"🏆 Optimal ({opt_pcts[0]:.1f}% / {opt_pcts[1]:.1f}% / {opt_pcts[2]:.1f}%)": opt_troops,
                "10 / 10 / 80 (Meta Standard)": [int(bt_march_size * 0.10), int(bt_march_size * 0.10), int(bt_march_size * 0.80)],
                "1 / 19 / 80 (Cav-Arch Split)": [int(bt_march_size * 0.01), int(bt_march_size * 0.19), int(bt_march_size * 0.80)],
                "33 / 33 / 33 (Equal Split)": [bt_march_size // 3, bt_march_size // 3, bt_march_size - 2 * (bt_march_size // 3)],
            }

            import altair as alt

            chart_rows = []
            opt_res = None
            for idx_p, (label, tr_vec) in enumerate(presets.items()):
                r_sim = simulate_bear_trap(
                    tr_vec, bt_stats_mat, bt_base_leads, bt_base_joiners,
                    tier=bt_tier, tg_level=bt_tg, widget_levels=bt_base_wids,
                    leader_stars=[s[0] for s in bt_base_stars],
                    stats_include_active_widgets=bt_from_report, trap_lvl=bt_trap_lvl,
                    runs=int(bt_mc_runs), hero_db=hero_db, valora_pct=bt_valora, stats_include_hero_cards=True
                )

                if opt_res is None:
                    opt_res = r_sim
                delta_str = "Best" if idx_p == 0 else f"{((r_sim['avg_damage'] / max(1.0, opt_res['avg_damage'])) - 1.0) * 100.0:+.1f}%"
                chart_rows.append({
                    "Formation": label,
                    "Infantry": tr_vec[0],
                    "Cavalry": tr_vec[1],
                    "Archers": tr_vec[2],
                    "Avg": r_sim["avg_damage"],
                    "P10": r_sim["p10"],
                    "P90": r_sim["p90"],
                    "Delta": delta_str,
                    "TextLabel": f"{r_sim['avg_damage']/1e6:.1f}M ({delta_str})",
                    "IsOptimal": (idx_p == 0),
                })

            st.markdown("### 1️⃣ Optimal Troop Ratio (Current Leads & Joiners)")
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric("Infantry to Send", f"{opt_troops[0]:,}", f"{opt_pcts[0]:.1f}%", delta_color="off")
            bm2.metric("Cavalry to Send", f"{opt_troops[1]:,}", f"{opt_pcts[1]:.1f}%", delta_color="off")
            bm3.metric("Archers to Send", f"{opt_troops[2]:,}", f"{opt_pcts[2]:.1f}%", delta_color="off")
            bm4.metric("Expected 10-Rd Score", f"{opt_res['avg_damage']:,.0f}")

            # --- Stacked 100% March Composition Bar (Pure HTML/CSS) ---
            segments = [
                ("Infantry", opt_pcts[0], opt_troops[0], "#3B82F6"),
                ("Cavalry",  opt_pcts[1], opt_troops[1], "#F59E0B"),
                ("Archers",  opt_pcts[2], opt_troops[2], "#10B981"),
            ]
            bar_html = (
                '<div style="display:flex; width:100%; height:48px; border-radius:8px; overflow:hidden; '
                'margin:8px 0 18px 0; font-family:sans-serif; font-weight:600; font-size:13px; color:#FFFFFF;">'
            )
            for name, pct, cnt, color in segments:
                if pct <= 0:
                    continue
                if pct >= 14:
                    lbl = f"{name}<br><span style='font-weight:400; font-size:11px;'>{pct:.1f}% ({cnt:,})</span>"
                elif pct >= 6:
                    lbl = f"{pct:.1f}%"
                else:
                    lbl = ""
                bar_html += (
                    f'<div title="{name}: {cnt:,} ({pct:.1f}%)" '
                    f'style="width:{pct:.2f}%; background:{color}; display:flex; align-items:center; '
                    f'justify-content:center; text-align:center; line-height:1.15; white-space:nowrap; overflow:hidden;">'
                    f'{lbl}</div>'
                )
            bar_html += "</div>"
            st.markdown(bar_html, unsafe_allow_html=True)

            col_rng, col_tri = st.columns([1.2, 1])

            # --- Left Column: Formation Comparison Range Chart (P10 – Mean – P90) ---
            with col_rng:
                st.markdown("#### 📊 Formation Comparison (P10–P90)")
                df_rng = pd.DataFrame(chart_rows)
                order = df_rng["Formation"].tolist()
                x_min = df_rng["P10"].min() * 0.94
                x_max = df_rng["P90"].max() * 1.18

                base = alt.Chart(df_rng).encode(
                    y=alt.Y("Formation:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12))
                )

                tooltips = [
                    alt.Tooltip("Formation:N"),
                    alt.Tooltip("Infantry:Q", format=","),
                    alt.Tooltip("Cavalry:Q", format=","),
                    alt.Tooltip("Archers:Q", format=","),
                    alt.Tooltip("Avg:Q", format=",.0f", title="Mean"),
                    alt.Tooltip("P10:Q", format=",.0f", title="10th Pct"),
                    alt.Tooltip("P90:Q", format=",.0f", title="90th Pct"),
                    alt.Tooltip("Delta:N", title="vs Optimal"),
                ]

                spread = base.mark_rule(size=6, strokeCap="round").encode(
                    x=alt.X("P10:Q", scale=alt.Scale(domain=[x_min, x_max]), axis=alt.Axis(format="~s", title="10-Round Damage")),
                    x2="P90:Q",
                    color=alt.condition(alt.datum.IsOptimal, alt.value("#10B981"), alt.value("#64748B")),
                    tooltip=tooltips,
                )

                dots = base.mark_circle(size=140, stroke="#0F172A", strokeWidth=1.5).encode(
                    x="Avg:Q",
                    color=alt.condition(alt.datum.IsOptimal, alt.value("#FACC15"), alt.value("#E2E8F0")),
                    tooltip=tooltips,
                )

                labels = base.mark_text(align="left", dx=8, fontSize=12, fontWeight="bold").encode(
                    x="P90:Q",
                    text="TextLabel:N",
                    color=alt.condition(alt.datum.IsOptimal, alt.value("#10B981"), alt.value("#CBD5E1")),
                )

                chart = (spread + dots + labels).properties(height=300).configure_view(strokeWidth=0)
                st.altair_chart(chart, use_container_width=True)

            # --- Right Column: Ternary Ratio Heatmap Triangle ---
            with col_tri:
                st.markdown("#### 🔺 Troop Ratio Heatmap")
                h_tri = math.sqrt(3.0) / 2.0

                c_weights = np.array([
                    (opt_res["class_avg"][i] / math.sqrt(opt_troops[i])) if opt_troops[i] > 0 else 0.0
                    for i in range(3)
                ], dtype=float)
                opt_score = max(1.0, float(opt_res["avg_damage"]))

                step = 2
                grid_rows = []
                for p_inf in range(0, 101, step):
                    for p_cav in range(0, 101 - p_inf, step):
                        p_arc = 100 - p_inf - p_cav
                        tr_i = bt_march_size * (p_inf / 100.0)
                        tr_c = bt_march_size * (p_cav / 100.0)
                        tr_a = bt_march_size * (p_arc / 100.0)
                        dmg = (
                            c_weights[0] * math.sqrt(tr_i)
                            + c_weights[1] * math.sqrt(tr_c)
                            + c_weights[2] * math.sqrt(tr_a)
                        )
                        grid_rows.append({
                            "x": (p_cav / 100.0) + 0.5 * (p_arc / 100.0),
                            "y": (p_arc / 100.0) * h_tri,
                            "Ratio": f"{p_inf}% / {p_cav}% / {p_arc}%",
                            "Damage": dmg,
                            "PctOpt": (dmg / opt_score) * 100.0,
                        })

                df_tri = pd.DataFrame(grid_rows)

                df_opt_pt = pd.DataFrame([{
                    "x": (opt_pcts[1] / 100.0) + 0.5 * (opt_pcts[2] / 100.0),
                    "y": (opt_pcts[2] / 100.0) * h_tri,
                    "Ratio": f"🏆 Optimal ({opt_pcts[0]:.1f}% / {opt_pcts[1]:.1f}% / {opt_pcts[2]:.1f}%)",
                    "Damage": opt_score,
                }])

                df_border = pd.DataFrame([
                    {"x": 0.0, "y": 0.0, "ord": 1},
                    {"x": 1.0, "y": 0.0, "ord": 2},
                    {"x": 0.5, "y": h_tri, "ord": 3},
                    {"x": 0.0, "y": 0.0, "ord": 4},
                ])
                df_corners = pd.DataFrame([
                    {"x": 0.5,   "y": h_tri + 0.05, "label": "Archers (100%)"},
                    {"x": -0.02, "y": -0.06,        "label": "Infantry (100%)"},
                    {"x": 1.02,  "y": -0.06,        "label": "Cavalry (100%)"},
                ])

                x_enc = alt.X("x:Q", scale=alt.Scale(domain=[-0.14, 1.14]), axis=None)
                y_enc = alt.Y("y:Q", scale=alt.Scale(domain=[-0.11, h_tri + 0.11]), axis=None)

                heat = alt.Chart(df_tri).mark_circle(size=42, opacity=0.95).encode(
                    x=x_enc, y=y_enc,
                    color=alt.Color(
                        "Damage:Q",
                        scale=alt.Scale(scheme="inferno"),
                        legend=alt.Legend(title="Damage", format="~s", orient="right")
                    ),
                    tooltip=[
                        alt.Tooltip("Ratio:N", title="I / C / A"),
                        alt.Tooltip("Damage:Q", format=",.0f", title="Est. Damage"),
                        alt.Tooltip("PctOpt:Q", format=".1f", title="% of Optimal"),
                    ],
                )

                border = alt.Chart(df_border).mark_line(color="#94A3B8", strokeWidth=1.5).encode(
                    x=x_enc, y=y_enc, order="ord:O"
                )

                corners = alt.Chart(df_corners).mark_text(
                    color="#E2E8F0", fontSize=11, fontWeight="bold"
                ).encode(x=x_enc, y=y_enc, text="label:N")

                opt_marker = alt.Chart(df_opt_pt).mark_point(
                    shape="diamond", size=170, filled=True,
                    color="#FFFFFF", stroke="#0F172A", strokeWidth=2
                ).encode(
                    x=x_enc, y=y_enc,
                    tooltip=[
                        alt.Tooltip("Ratio:N", title="Formation"),
                        alt.Tooltip("Damage:Q", format=",.0f", title="Avg Damage"),
                    ],
                )

                tri_chart = (heat + border + corners + opt_marker).properties(
                    width=360, height=320
                ).configure_view(strokeWidth=0)
                st.altair_chart(tri_chart, use_container_width=False)



            # 2. Lead Hero Trio Sweep
            if bt_mode == "Optimize Lead Heroes (+ Auto Optimal Ratio)":
                st.markdown("---")
                st.markdown("### 2️⃣ Top 10 Bear Trap Lead Hero Trios")
                inf_p = st.session_state.get("bt_pool_inf") or [bt_l1]
                cav_p = st.session_state.get("bt_pool_cav") or [bt_l2]
                arc_p = st.session_state.get("bt_pool_arc") or [bt_l3]

                lead_rows = []
                with st.spinner("Evaluating Bear Trap Lead Hero trios..."):
                    for trio in itertools.product(inf_p, cav_p, arc_p):
                        n_stars, n_wids = [], []
                        for h in trio:
                            st_tup, w_lvl = get_roster_hero(h, 10)
                            n_stars.append(st_tup)
                            n_wids.append(w_lvl)

                        adj_mat = swap_lead_heroes_stats(
                            bt_stats_mat, bt_base_leads, bt_base_stars, bt_base_wids,
                            list(trio), n_stars, n_wids, hero_db,
                            stats_include_baseline=bt_from_report, base_scenario="rally"
                        )
                        tr_opt, pct_opt = optimize_bear_ratio(
                            bt_march_size, adj_mat, list(trio), bt_base_joiners,
                            tier=bt_tier, tg_level=bt_tg, widget_levels=n_wids,
                            leader_stars=[s[0] for s in n_stars],
                            stats_include_active_widgets=False, trap_lvl=bt_trap_lvl,
                            min_inf_pct=bt_min_inf / 100.0, hero_db=hero_db
                        )
                        sim_r = simulate_bear_trap(
                            tr_opt, adj_mat, list(trio), bt_base_joiners,
                            tier=bt_tier, tg_level=bt_tg, widget_levels=n_wids,
                            leader_stars=[s[0] for s in n_stars],
                            stats_include_active_widgets=False, trap_lvl=bt_trap_lvl,
                            runs=int(bt_mc_runs), hero_db=hero_db, valora_pct=bt_valora
                        )
                        lbl = " / ".join(f"{h} ({st_t[0]}★ W{wl})" for h, st_t, wl in zip(trio, n_stars, n_wids))
                        lead_rows.append({
                            "Lead Trio": lbl,
                            "Optimal Ratio (I/C/A)": f"{pct_opt[0]:.0f}% / {pct_opt[1]:.0f}% / {pct_opt[2]:.0f}%",
                            "Avg 10-Rd Damage": sim_r["avg_damage"],
                            "10th–90th Range": f"{sim_r['p10']:,.0f} – {sim_r['p90']:,.0f}",
                        })

                lead_rows.sort(key=lambda x: x["Avg 10-Rd Damage"], reverse=True)
                top_dmg = max(1.0, lead_rows[0]["Avg 10-Rd Damage"])
                display_leads = []
                for idx_r, row in enumerate(lead_rows[:10], 1):
                    display_leads.append({
                        "Rank": idx_r,
                        "Lead Trio": row["Lead Trio"],
                        "Optimal Ratio (I/C/A)": row["Optimal Ratio (I/C/A)"],
                        "Avg 10-Rd Damage": f"{row['Avg 10-Rd Damage']:,.0f}",
                        "vs Baseline": f"{((row['Avg 10-Rd Damage'] / max(1.0, opt_res['avg_damage'])) - 1.0) * 100.0:+.1f}%",
                        "Score % of #1": round((row["Avg 10-Rd Damage"] / top_dmg) * 100.0, 1),
                        "10th–90th Range": row["10th–90th Range"],
                    })
                st.dataframe(
                    pd.DataFrame(display_leads),
                    column_config={"Score % of #1": st.column_config.ProgressColumn("Score % of #1", format="%.1f%%", min_value=0.0, max_value=100.0)},
                    hide_index=True, use_container_width=True
                )

            # 3. Joiner Hero Sweep
            elif bt_mode == "Optimize 4 Joiner Heroes":
                st.markdown("---")
                st.markdown("### 2️⃣ Top 10 Bear Trap Joiner Lineups")
                j_pool = [h for h in st.session_state.get("bt_joiner_pool", []) if h != "None"] or ["Chenko", "Amane"]
                combos = list(itertools.combinations_with_replacement(j_pool, 4))

                def _fmt_j(c_tup):
                    return " + ".join(f"{cnt}× {h}" for h, cnt in Counter(c_tup).most_common())

                joiner_rows = []
                prog = st.progress(0)
                screen_n = 25 if len(combos) > 150 else int(bt_mc_runs)
                stage1 = []

                for c_idx, combo in enumerate(combos):
                    sim_r = simulate_bear_trap(
                        opt_troops, bt_stats_mat, bt_base_leads, list(combo),
                        tier=bt_tier, tg_level=bt_tg, widget_levels=bt_base_wids,
                        leader_stars=[s[0] for s in bt_base_stars],
                        stats_include_active_widgets=bt_from_report, trap_lvl=bt_trap_lvl,
                        runs=screen_n, hero_db=hero_db, valora_pct=bt_valora
                    )
                    stage1.append((combo, sim_r))
                    if c_idx % 15 == 0 or c_idx == len(combos) - 1:
                        prog.progress((c_idx + 1) / float(len(combos)))

                stage1.sort(key=lambda x: x[1]["avg_damage"], reverse=True)
                finalists = stage1[:15]
                if len(combos) > 150:
                    finalists = []
                    for combo, _ in stage1[:15]:
                        sim_r = simulate_bear_trap(
                            opt_troops, bt_stats_mat, bt_base_leads, list(combo),
                            tier=bt_tier, tg_level=bt_tg, widget_levels=bt_base_wids,
                            leader_stars=[s[0] for s in bt_base_stars],
                            stats_include_active_widgets=bt_from_report, trap_lvl=bt_trap_lvl,
                            runs=int(bt_mc_runs), hero_db=hero_db,valora_pct=bt_valora
                        )
                        finalists.append((combo, sim_r))
                    finalists.sort(key=lambda x: x[1]["avg_damage"], reverse=True)

                prog.empty()
                top_j_dmg = max(1.0, finalists[0][1]["avg_damage"])
                for idx_r, (combo, sim_r) in enumerate(finalists[:10], 1):
                    joiner_rows.append({
                        "Rank": idx_r,
                        "Joiner Lineup": _fmt_j(combo),
                        "Avg 10-Rd Damage": f"{sim_r['avg_damage']:,.0f}",
                        "vs Current Joiners": f"{((sim_r['avg_damage'] / max(1.0, opt_res['avg_damage'])) - 1.0) * 100.0:+.1f}%",
                        "Score % of #1": round((sim_r["avg_damage"] / top_j_dmg) * 100.0, 1),
                        "10th–90th Range": f"{sim_r['p10']:,.0f} – {sim_r['p90']:,.0f}",
                    })
                st.dataframe(
                    pd.DataFrame(joiner_rows),
                    column_config={"Score % of #1": st.column_config.ProgressColumn("Score % of #1", format="%.1f%%", min_value=0.0, max_value=100.0)},
                    hide_index=True, use_container_width=True
                )


    # =========================================================================
    # --- TAB 3: SURGICAL HERO GEAR OPTIMIZER ---
    # =========================================================================

    with tab_gear:
        st.header("🎯 Surgical Hero Gear Optimizer")
        st.caption("Calculates exact combat ROI for Helm, Glove, Chest, and Boot upgrades until materials are exhausted. Battle context here is shared with Charms & Governor Gear.")

                # Key = current level sitting right before the promotion gate
        # Value = [Required Mastery, Required Mithril, Required Mythic Pieces]
        ascension_table = {
            100: [10,  0,  2],  # 100 -> 101 (Mythic -> Red Imbuement)
            119: [11, 10,  3],  # 119 -> 120
            139: [12, 20,  5],  # 139 -> 140
            159: [13, 30,  5],  # 159 -> 160
            179: [14, 40, 10],  # 179 -> 180
            199: [15, 50, 10],  # 199 -> 200
        }


        st.markdown("### ⚔️ Battle Context & Deployment Settings")
        role_col, prec_col = st.columns(2)
        with role_col:
            opt_role = st.radio(
                "Target Optimization Strategy Role",
                ["Rally Attacker", "Garrison Defender"],
                horizontal=True,
                key="g_opt_role"
            )
        with prec_col:
            mc_precision = st.slider("Simulation Precision (Monte Carlo Runs)", 20, 250, 100, step=10, key="g_precision_slider")

        def auto_gen_balanced_opp_cb():
            """Generates a balanced rival matched to your stats, tier/TG, and march size."""
            role = st.session_state.get("g_opt_role", "Rally Attacker")
            diff_lbl = st.session_state.get("g_opp_diff", "Equal Peer (1.00×)")
            mult = 1.10 if "+10%" in diff_lbl else (0.90 if "-10%" in diff_lbl else 1.00)

            my_tr_total = max(100000, int(
                st.session_state.get("g_my_inf", 92887)
                + st.session_state.get("g_my_cav", 37154)
                + st.session_state.get("g_my_arc", 55731)
            ))

            # Assign standard meta ratio & heroes for the opposite role
            if role == "Rally Attacker":
                # Rival is a balanced Garrison Defender (60 / 20 / 20)
                ratio = (0.60, 0.20, 0.20)
                pref_leads = ["Alcar", "Sophie", "Vivian"]
                pref_joiners = ["Howard", "Howard", "Gordon", "Gordon"]
            else:
                # Rival is a balanced Rally Attacker (50 / 15 / 35)
                ratio = (0.50, 0.15, 0.35)
                pref_leads = ["Amadeus", "Petra", "Rosa"]
                pref_joiners = ["Chenko", "Chenko", "Amane", "Amane"]

            st.session_state["g_opp_tier"] = int(st.session_state.get("g_my_tier", 10))
            st.session_state["g_opp_tg"] = int(st.session_state.get("g_my_tg", 5))
            st.session_state["g_opp_inf"] = int(round(my_tr_total * ratio[0]))
            st.session_state["g_opp_cav"] = int(round(my_tr_total * ratio[1]))
            st.session_state["g_opp_arc"] = my_tr_total - st.session_state["g_opp_inf"] - st.session_state["g_opp_cav"]

            for idx_h, h_pref in enumerate(pref_leads, 1):
                fallback_h = st.session_state.get(f"g_my_h{idx_h}", "None")
                st.session_state[f"g_opp_h{idx_h}"] = h_pref if h_pref in hero_db else fallback_h
                st.session_state[f"g_opp_w{idx_h}"] = int(st.session_state.get(f"g_my_w{idx_h}", 10))

            for idx_j, j_pref in enumerate(pref_joiners, 1):
                st.session_state[f"g_opp_j{idx_j}"] = j_pref if j_pref in hero_db else "None"

            for sc in STAT_CODES:
                my_val = float(st.session_state.get(f"g_my_{sc}", 900.0))
                st.session_state[f"g_opp_{sc}"] = round(my_val * mult, 1)

            st.session_state["g_opp_from_report"] = bool(st.session_state.get("g_my_from_report", True))
            st.session_state["sync_notice"] = f"⚖️ Auto-generated balanced {diff_lbl} opponent matched to your deployment."

        opp_gen1, opp_gen2 = st.columns([1.2, 1.8])
        with opp_gen1:
            st.selectbox(
                "Auto-Opponent Scaling",
                ["Equal Peer (1.00×)", "Tougher Rival (+10%)", "Softer Target (-10%)"],
                index=0,
                key="g_opp_diff",
                help="Equal Peer (1.00×) gives the cleanest 50/50 marginal stat ROI."
            )
        with opp_gen2:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            st.button(
                "⚖️ Auto-Generate Balanced Opponent from My Stats",
                on_click=auto_gen_balanced_opp_cb,
                use_container_width=True
            )


        ctx_exp1, ctx_exp2 = st.columns(2)

        with ctx_exp1:
            st.markdown("#### 🏹 Your Deployment Profile")
            mt1, mt2 = st.columns(2)
            my_tier = mt1.selectbox("Your Troop Tier", range(1, 12), index=9, key="g_my_tier")
            my_tg = mt2.selectbox("Your TG Level", range(0, 9), index=5, key="g_my_tg")

            my_inf = st.number_input("Your Infantry Count", min_value=0, value=92887, step=10000, key="g_my_inf")
            my_cav = st.number_input("Your Cavalry Count", min_value=0, value=37154, step=10000, key="g_my_cav")
            my_arc = st.number_input("Your Archer Count", min_value=0, value=55731, step=10000, key="g_my_arc")

            st.markdown("**Your Active Hero Selection & Widgets**")
            h_col1, h_col2, h_col3 = st.columns(3)
            my_h1 = h_col1.selectbox("Infantry Hero", infantry_heroes, index=infantry_heroes.index("Zoe") if "Zoe" in infantry_heroes else 0, key="g_my_h1")
            my_w1 = h_col1.number_input("Inf Widget", 0, 10, 10, key="g_my_w1")
            my_h2 = h_col2.selectbox("Cavalry Hero", cavalry_heroes, index=cavalry_heroes.index("Petra") if "Petra" in cavalry_heroes else 0, key="g_my_h2")
            my_w2 = h_col2.number_input("Cav Widget", 0, 10, 10, key="g_my_w2")
            my_h3 = h_col3.selectbox("Archer Hero", archer_heroes, index=archer_heroes.index("Vivian") if "Vivian" in archer_heroes else 0, key="g_my_h3")
            my_w3 = h_col3.number_input("Arc Widget", 0, 10, 10, key="g_my_w3")

            with st.expander("Your Supporter / Joiner Heroes (Optional)", expanded=False):
                mj_c1, mj_c2, mj_c3, mj_c4 = st.columns(4)
                my_j1 = mj_c1.selectbox("Joiner 1", hero_list, index=0, key="g_my_j1")
                my_j2 = mj_c2.selectbox("Joiner 2", hero_list, index=0, key="g_my_j2")
                my_j3 = mj_c3.selectbox("Joiner 3", hero_list, index=0, key="g_my_j3")
                my_j4 = mj_c4.selectbox("Joiner 4", hero_list, index=0, key="g_my_j4")

            with st.expander("Your Exact Battle Report Stats", expanded=True):
                y_c1, y_c2, y_c3 = st.columns(3)
                with y_c1:
                    my_ia = st.number_input("Inf Atk %", value=959.0, key="g_my_ia")
                    my_id = st.number_input("Inf Def %", value=968.5, key="g_my_id")
                    my_il = st.number_input("Inf Let %", value=862.5, key="g_my_il")
                    my_ih = st.number_input("Inf HP %", value=911.9, key="g_my_ih")
                with y_c2:
                    my_ca = st.number_input("Cav Atk %", value=1002.1, key="g_my_ca")
                    my_cd = st.number_input("Cav Def %", value=968.1, key="g_my_cd")
                    my_cl = st.number_input("Cav Let %", value=796.1, key="g_my_cl")
                    my_ch = st.number_input("Cav HP %", value=605.8, key="g_my_ch")
                with y_c3:
                    my_aa = st.number_input("Arc Atk %", value=1259.1, key="g_my_aa")
                    my_ad = st.number_input("Arc Def %", value=1182.1, key="g_my_ad")
                    my_al = st.number_input("Arc Let %", value=947.0, key="g_my_al")
                    my_ah = st.number_input("Arc HP %", value=774.7, key="g_my_ah")

        with ctx_exp2:
            st.markdown("#### 🛡️ Rival Target Environment")
            ot1, ot2 = st.columns(2)
            opp_tier = ot1.selectbox("Rival Troop Tier", range(1, 12), index=9, key="g_opp_tier")
            opp_tg = ot2.selectbox("Rival TG Level", range(0, 9), index=5, key="g_opp_tg")

            opp_inf = st.number_input("Rival Infantry Count", min_value=0, value=354645, step=10000, key="g_opp_inf")
            opp_cav = st.number_input("Rival Cavalry Count", min_value=0, value=290262, step=10000, key="g_opp_cav")
            opp_arc = st.number_input("Rival Archer Count", min_value=0, value=582336, step=10000, key="g_opp_arc")

            st.markdown("**Rival Active Hero Selection & Widgets**")
            oh_col1, oh_col2, oh_col3 = st.columns(3)
            opp_h1 = oh_col1.selectbox("Rival Inf Hero", infantry_heroes, index=infantry_heroes.index("Zoe") if "Zoe" in infantry_heroes else 0, key="g_opp_h1")
            opp_w1 = oh_col1.number_input("Rival Inf W", 0, 10, 10, key="g_opp_w1")
            opp_h2 = oh_col2.selectbox("Rival Cav Hero", cavalry_heroes, index=cavalry_heroes.index("Petra") if "Petra" in cavalry_heroes else 0, key="g_opp_h2")
            opp_w2 = oh_col2.number_input("Rival Cav W", 0, 10, 10, key="g_opp_w2")
            opp_h3 = oh_col3.selectbox("Rival Arc Hero", archer_heroes, index=archer_heroes.index("Marlin") if "Marlin" in archer_heroes else 0, key="g_opp_h3")
            opp_w3 = oh_col3.number_input("Rival Arc W", 0, 10, 10, key="g_opp_w3")

            with st.expander("Rival Supporter / Joiner Heroes (Optional)", expanded=False):
                oj_c1, oj_c2, oj_c3, oj_c4 = st.columns(4)
                opp_j1 = oj_c1.selectbox("Rival Joiner 1", hero_list, index=0, key="g_opp_j1")
                opp_j2 = oj_c2.selectbox("Rival Joiner 2", hero_list, index=0, key="g_opp_j2")
                opp_j3 = oj_c3.selectbox("Rival Joiner 3", hero_list, index=0, key="g_opp_j3")
                opp_j4 = oj_c4.selectbox("Rival Joiner 4", hero_list, index=0, key="g_opp_j4")

            with st.expander("Rival Exact Battle Report Stats", expanded=True):
                o_c1, o_c2, o_c3 = st.columns(3)
                with o_c1:
                    opp_ia = st.number_input("Inf Atk %", value=600.7, key="g_opp_ia")
                    opp_id = st.number_input("Inf Def %", value=555.5, key="g_opp_id")
                    opp_il = st.number_input("Inf Let %", value=309.0, key="g_opp_il")
                    opp_ih = st.number_input("Inf HP %", value=320.1, key="g_opp_ih")
                with o_c2:
                    opp_ca = st.number_input("Cav Atk %", value=631.4, key="g_opp_ca")
                    opp_cd = st.number_input("Cav Def %", value=597.9, key="g_opp_cd")
                    opp_cl = st.number_input("Cav Let %", value=285.0, key="g_opp_cl")
                    opp_ch = st.number_input("Cav HP %", value=293.3, key="g_opp_ch")
                with o_c3:
                    opp_aa = st.number_input("Arc Atk %", value=586.3, key="g_opp_aa")
                    opp_ad = st.number_input("Arc Def %", value=526.4, key="g_opp_ad")
                    opp_al = st.number_input("Arc Let %", value=304.8, key="g_opp_al")
                    opp_ah = st.number_input("Arc HP %", value=291.5, key="g_opp_ah")

        st.markdown("---")
        g_main, g_side = st.columns([2, 1])

        with g_side:
            st.markdown("### 🎒 Your Asset Inventory")
            with st.expander("✨ Hero Gear XP Quantities", expanded=True):
                green_books = st.number_input("10 XP Part (Green)", min_value=0, value=50, step=10, key="g_xp_green")
                purple_books = st.number_input("100 XP Part (Purple)", min_value=0, value=15, step=5, key="g_xp_purple")
                com_gear = st.number_input("Common Gear (10 XP)", min_value=0, value=20, key="g_xp_com")
                uncom_gear = st.number_input("Uncommon Gear (30 XP)", min_value=0, value=10, key="g_xp_uncom")
                rare_gear = st.number_input("Rare Gear (60 XP)", min_value=0, value=5, key="g_xp_rare")
                epic_gear = st.number_input("Epic Gear (150 XP)", min_value=0, value=2, key="g_xp_epic")

                calculated_xp_pool = (green_books * 10) + (purple_books * 100) + (com_gear * 10) + (uncom_gear * 30) + (rare_gear * 60) + (epic_gear * 150)
                st.info(f"**Total Available XP Reservoir:** {calculated_xp_pool:,.0f} XP")

            with st.expander("🔨 Mastery & Ascension Forge Assets", expanded=True):
                inv_hammers = st.number_input("Available Forgehammers", min_value=0, value=350, key="g_inv_hammers")
                inv_mithril = st.number_input("Available Mithril", min_value=0, value=15, key="g_inv_mithril")
                inv_mythic_pieces = st.number_input("Available Mythic Gear Duplicates", min_value=0, value=4, key="g_inv_pieces")

        with g_main:
            st.markdown("### 🏛️ Active Structural Profiles")
            monotonicity_guard = st.toggle("Engage Monotonicity Guard", value=True, key="g_mono_toggle")
            st.markdown("#### Granular Hero Gear States")

            def create_gear_slot_ui(slot_name, default_tier, default_lvl, default_mast, key_prefix):
                st.markdown(f"**{slot_name}**")
                tier = st.selectbox("Tier", ["Epic", "Mythic", "Red"], index=["Epic", "Mythic", "Red"].index(default_tier), key=f"{key_prefix}_t")
                lvl = st.number_input("Enhance Lvl", 0, 200, default_lvl, key=f"{key_prefix}_l")
                mast = st.number_input("Mastery", 0, 20, default_mast, key=f"{key_prefix}_m")
                return {"tier": tier, "lvl": lvl, "mastery": mast}

            with st.expander("🛡️ Infantry Hero Gear", expanded=True):
                i_c1, i_c2, i_c3, i_c4 = st.columns(4)
                with i_c1: inf_helm = create_gear_slot_ui("Helm (Lethality)", "Mythic", 83, 4, "g_inf_helm")
                with i_c2: inf_gloves = create_gear_slot_ui("Gloves (Health)", "Red", 120, 11, "g_inf_gloves")
                with i_c3: inf_chest = create_gear_slot_ui("Chest (Health)", "Mythic", 100, 7, "g_inf_chest")
                with i_c4: inf_boots = create_gear_slot_ui("Boots (Lethality)", "Mythic", 85, 5, "g_inf_boots")

            with st.expander("🏇 Cavalry Hero Gear", expanded=True):
                c_c1, c_c2, c_c3, c_c4 = st.columns(4)
                with c_c1: cav_helm = create_gear_slot_ui("Helm (Lethality)", "Mythic", 87, 5, "g_cav_helm")
                with c_c2: cav_gloves = create_gear_slot_ui("Gloves (Health)", "Mythic", 48, 1, "g_cav_gloves")
                with c_c3: cav_chest = create_gear_slot_ui("Chest (Health)", "Mythic", 48, 1, "g_cav_chest")
                with c_c4: cav_boots = create_gear_slot_ui("Boots (Lethality)", "Mythic", 87, 5, "g_cav_boots")

            with st.expander("🏹 Archer Hero Gear", expanded=True):
                a_c1, a_c2, a_c3, a_c4 = st.columns(4)
                with a_c1: arc_helm = create_gear_slot_ui("Helm (Lethality)", "Mythic", 84, 5, "g_arc_helm")
                with a_c2: arc_gloves = create_gear_slot_ui("Gloves (Health)", "Mythic", 61, 2, "g_arc_gloves")
                with a_c3: arc_chest = create_gear_slot_ui("Chest (Health)", "Mythic", 61, 2, "g_arc_chest")
                with a_c4: arc_boots = create_gear_slot_ui("Boots (Lethality)", "Mythic", 87, 5, "g_arc_boots")

            st.markdown("---")

        # Shared matchup evaluator used by Hero Gear, Charms, and Governor Gear
        def evaluate_upgrade_matchup(my_stats_matrix, runs):
            opp_stats_matrix = np.array([
                [opp_ia, opp_id, opp_il, opp_ih],
                [opp_ca, opp_cd, opp_cl, opp_ch],
                [opp_aa, opp_ad, opp_al, opp_ah]
            ], dtype=float)

            my_inc_w = bool(st.session_state.get("g_my_from_report", True))
            opp_inc_w = bool(st.session_state.get("g_opp_from_report", True))

            my_march = TroopSide(
                [my_inf, my_cav, my_arc], my_stats_matrix,
                [my_h1, my_h2, my_h3], [my_j1, my_j2, my_j3, my_j4],
                my_tier, my_tg, [my_w1, my_w2, my_w3, 0, 0, 0, 0],
                stats_include_widgets=my_inc_w
            )
            opp_march = TroopSide(
                [opp_inf, opp_cav, opp_arc], opp_stats_matrix,
                [opp_h1, opp_h2, opp_h3], [opp_j1, opp_j2, opp_j3, opp_j4],
                opp_tier, opp_tg, [opp_w1, opp_w2, opp_w3, 0, 0, 0, 0],
                stats_include_widgets=opp_inc_w
            )

            attacker_side = my_march if opt_role == "Rally Attacker" else opp_march
            defender_side = opp_march if opt_role == "Rally Attacker" else my_march

            wins = 0
            my_surv_total = 0.0
            opp_surv_total = 0.0

            for run_idx in range(runs):
                np.random.seed(42 + run_idx)  # Locks RNG per battle so Before/After face identical procs
                final_g, logs = kingshot_multirally_sim2([attacker_side.clone()], defender_side.clone())

                att_rem = float(np.sum(logs[0]['attacker_surviving']))
                def_rem = float(np.sum(final_g.troops))

                if opt_role == "Rally Attacker":
                    my_surv_total += att_rem
                    opp_surv_total += def_rem
                    if def_rem <= 0:
                        wins += 1
                else:
                    my_surv_total += def_rem
                    opp_surv_total += att_rem
                    if def_rem > 0:
                        wins += 1

            win_prob_pct = (wins / float(runs)) * 100.0
            avg_my_surv = my_surv_total / float(runs)
            avg_opp_surv = opp_surv_total / float(runs)
            combat_score = (win_prob_pct * 500.0) + avg_my_surv - avg_opp_surv
            return combat_score, win_prob_pct, avg_my_surv, avg_opp_surv

        if st.button("🚀 Execute Exhaustive Hero Gear Optimization Pass", type="primary", use_container_width=True, key="g_run_pass_btn"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            current_profile = {
                "infantry": {"Helm": inf_helm, "Gloves": inf_gloves, "Chest": inf_chest, "Boots": inf_boots},
                "cavalry": {"Helm": cav_helm, "Gloves": cav_gloves, "Chest": cav_chest, "Boots": cav_boots},
                "archer": {"Helm": arc_helm, "Gloves": arc_gloves, "Chest": arc_chest, "Boots": arc_boots}
            }
            wallet = {"XP": calculated_xp_pool, "Forgehammer": inv_hammers, "Mithril": inv_mithril, "Mythic Piece": inv_mythic_pieces}

            def get_piece_effective_stat(tier, lvl, mastery):
                return (get_hero_gear_stat(tier, lvl) * 100.0) * (1.0 + (mastery * 0.10))
            
            def get_imbuement_exp_bonuses(tier, lvl, slot):
                """Returns (atk_bonus, def_bonus) for Expedition marches from Red Imbuement milestones."""
                if tier != "Red":
                    return 0.0, 0.0
                atk_b, def_b = 0.0, 0.0
                if slot in ["Helm", "Chest"]:
                    if lvl >= 120: atk_b += 20.0
                    if lvl >= 160: def_b += 30.0
                    if lvl >= 200: atk_b += 50.0
                else:  # Gloves, Boots
                    if lvl >= 120: def_b += 20.0
                    if lvl >= 160: atk_b += 30.0
                    if lvl >= 200: def_b += 50.0
                return atk_b, def_b


            def build_modified_my_stats(profile_state):
                my_stats_matrix = np.array([[my_ia, my_id, my_il, my_ih], [my_ca, my_cd, my_cl, my_ch], [my_aa, my_ad, my_al, my_ah]], dtype=float)
                for r, troop in enumerate(["infantry", "cavalry", "archer"]):
                    curr_leth = get_piece_effective_stat(**current_profile[troop]["Helm"]) + get_piece_effective_stat(**current_profile[troop]["Boots"])
                    test_leth = get_piece_effective_stat(**profile_state[troop]["Helm"]) + get_piece_effective_stat(**profile_state[troop]["Boots"])
                    my_stats_matrix[r, 2] += (test_leth - curr_leth)

                    curr_hp = get_piece_effective_stat(**current_profile[troop]["Gloves"]) + get_piece_effective_stat(**current_profile[troop]["Chest"])
                    test_hp = get_piece_effective_stat(**profile_state[troop]["Gloves"]) + get_piece_effective_stat(**profile_state[troop]["Chest"])
                    my_stats_matrix[r, 3] += (test_hp - curr_hp)

                    # Apply Red Imbuement Expedition Attack (col 0) and Defense (col 1)
                    for slot in ["Helm", "Gloves", "Chest", "Boots"]:
                        c_atk, c_def = get_imbuement_exp_bonuses(current_profile[troop][slot]["tier"], current_profile[troop][slot]["lvl"], slot)
                        t_atk, t_def = get_imbuement_exp_bonuses(profile_state[troop][slot]["tier"], profile_state[troop][slot]["lvl"], slot)
                        my_stats_matrix[r, 0] += (t_atk - c_atk)
                        my_stats_matrix[r, 1] += (t_def - c_def)
                return my_stats_matrix


            status_text.markdown("**📊 Evaluating Baseline Matchup (Before Upgrades)...**")
            base_my_stats = build_modified_my_stats(current_profile)
            base_score, before_win_pct, before_my_surv, before_opp_surv = evaluate_upgrade_matchup(base_my_stats, mc_precision)

            status_text.markdown("**🧭 Measuring Combat Stat Gradients (Lethality & Health per Class)...**")
            stat_sensitivity = {"infantry": {}, "cavalry": {}, "archer": {}}
            test_bump = 40.0
            for r, t_name in enumerate(["infantry", "cavalry", "archer"]):
                for col_idx, s_label in [(0, "Attack"), (1, "Defense"), (2, "Lethality"), (3, "Health")]:
                    bumped_stats = np.copy(base_my_stats)
                    bumped_stats[r, col_idx] += test_bump
                    b_score, _, _, _ = evaluate_upgrade_matchup(bumped_stats, mc_precision)
                    stat_sensitivity[t_name][s_label] = max(1.0, (b_score - base_score) / test_bump)

            progress_bar.progress(0.25)

            budget_multipliers = [1.0, 0.90, 0.80] if monotonicity_guard else [1.0]
            best_overall_roadmap, best_final_score = [], -1e18
            best_wallet_remainder, best_final_profile, best_piece_costs = {}, {}, {}

            max_budget = {k: max(1, v) for k, v in wallet.items()}
            stat_type_map = {"Helm": "Lethality", "Gloves": "Health", "Chest": "Health", "Boots": "Lethality"}

            def calculate_normalized_efficiency(combat_gain, cost_dict, is_red_gear=False):
                budget_used_pct = 0.0
                for item, amount in cost_dict.items():
                    if amount <= 0:
                        continue
                    pct = amount / max_budget[item]
                    if item in ["Forgehammer", "Mithril", "Mythic Piece"] or (item == "XP" and is_red_gear):
                        pct *= 10.0
                    budget_used_pct += pct
                return combat_gain / max(0.0001, budget_used_pct * 100.0)

            for b_idx, budget_mod in enumerate(budget_multipliers):
                loop_wallet = {k: int(v * budget_mod) for k, v in wallet.items()}
                loop_state_profile = copy.deepcopy(current_profile)
                current_roadmap = []
                piece_costs = {t: {s: {} for s in ["Helm", "Gloves", "Chest", "Boots"]} for t in ["infantry", "cavalry", "archer"]}

                iteration = 0
                while True:
                    iteration += 1
                    if iteration > 3000:
                        break
                    if iteration % 5 == 1:
                        status_text.markdown(f"**🔍 Budget Path {b_idx + 1}/{len(budget_multipliers)} | Step #{iteration}...**")

                    candidates = []
                    for troop in ["infantry", "cavalry", "archer"]:
                        for slot in ["Helm", "Gloves", "Chest", "Boots"]:
                            current_lvl = loop_state_profile[troop][slot]["lvl"]
                            current_tier = loop_state_profile[troop][slot]["tier"]
                            current_mastery = loop_state_profile[troop][slot]["mastery"]
                            s_type = stat_type_map[slot]
                            curr_stat_val = get_piece_effective_stat(current_tier, current_lvl, current_mastery)

                            if current_lvl in ascension_table:
                                req_mastery, req_mithril, req_mythic_pieces = ascension_table[current_lvl]
                                if current_mastery >= req_mastery and loop_wallet["Mithril"] >= req_mithril and loop_wallet["Mythic Piece"] >= req_mythic_pieces:
                                    next_tier = "Red" if (current_lvl == 100 and current_tier == "Mythic") else current_tier
                                    base_delta = max(0.01, get_piece_effective_stat(next_tier, current_lvl + 1, current_mastery) - curr_stat_val)
                                    c_atk, c_def = get_imbuement_exp_bonuses(current_tier, current_lvl, slot)
                                    n_atk, n_def = get_imbuement_exp_bonuses(next_tier, current_lvl + 1, slot)
                                    atk_delta, def_delta = (n_atk - c_atk), (n_def - c_def)

                                    combat_gain = (
                                        (base_delta * stat_sensitivity[troop][s_type])
                                        + (atk_delta * stat_sensitivity[troop]["Attack"])
                                        + (def_delta * stat_sensitivity[troop]["Defense"])
                                    )
                                    costs = {"Mithril": req_mithril, "Mythic Piece": req_mythic_pieces}
                                    candidates.append({
                                        "type": "hero_ascend", "troop": troop, "slot": slot, "next_tier": next_tier,
                                        "label": f"🔺 Ascend {troop.capitalize()} {slot} past Lvl {current_lvl} gate ({next_tier})",
                                        "cost": costs, "efficiency": calculate_normalized_efficiency(combat_gain, costs, True),
                                        "stat_delta": base_delta + atk_delta + def_delta
                                    })

                            else:
                                req_xp = calculate_hero_gear_xp_cost(current_lvl)
                                if req_xp > 0 and loop_wallet["XP"] >= req_xp and current_lvl < 200:
                                    stat_delta = max(0.001, get_piece_effective_stat(current_tier, current_lvl + 1, current_mastery) - curr_stat_val)
                                    costs = {"XP": req_xp}
                                    candidates.append({
                                        "type": "hero_lvl", "troop": troop, "slot": slot, "next_tier": current_tier,
                                        "label": f"Enhance {troop.capitalize()} {slot} to Lvl {current_lvl + 1} ({current_tier})",
                                        "cost": costs, "efficiency": calculate_normalized_efficiency(stat_delta * stat_sensitivity[troop][s_type], costs, current_lvl >= 100), "stat_delta": stat_delta
                                    })

                          # Mastery Forging only applies to Mythic/Red gear at Enhancement >= 20
                            if current_tier != "Epic" and current_lvl >= 20 and current_mastery < 20:
                                req_hammers = (current_mastery + 1) * 10
                                req_pieces = max(0, current_mastery - 9)
                                if loop_wallet["Forgehammer"] >= req_hammers and loop_wallet["Mythic Piece"] >= req_pieces:
                                    stat_delta = max(0.01, get_piece_effective_stat(current_tier, current_lvl, current_mastery + 1) - curr_stat_val)
                                    costs = {"Forgehammer": req_hammers, "Mythic Piece": req_pieces}
                                    candidates.append({
                                        "type": "hero_mastery", "troop": troop, "slot": slot, "next_tier": current_tier,
                                        "label": f"⭐ Mastery Forge {troop.capitalize()} {slot} to Star Lvl {current_mastery + 1}",
                                        "cost": costs, "efficiency": calculate_normalized_efficiency(stat_delta * stat_sensitivity[troop][s_type], costs), "stat_delta": stat_delta
                                    })


                    if not candidates:
                        break

                    candidates.sort(key=lambda x: x["efficiency"], reverse=True)
                    winner = candidates[0]
                    for name, value in winner["cost"].items():
                        if value > 0:
                            loop_wallet[name] -= value
                            piece_costs[winner["troop"]][winner["slot"]][name] = piece_costs[winner["troop"]][winner["slot"]].get(name, 0) + value

                    if winner["type"] in ["hero_lvl", "hero_ascend"]:
                        loop_state_profile[winner["troop"]][winner["slot"]]["lvl"] += 1
                        loop_state_profile[winner["troop"]][winner["slot"]]["tier"] = winner["next_tier"]
                    else:
                        loop_state_profile[winner["troop"]][winner["slot"]]["mastery"] += 1

                    current_roadmap.append(winner)

                progress_bar.progress(0.25 + (0.75 * ((b_idx + 1) / len(budget_multipliers))))
                final_score, _, _, _ = evaluate_upgrade_matchup(build_modified_my_stats(loop_state_profile), mc_precision)
                if final_score > best_final_score:
                    best_final_score = final_score
                    best_overall_roadmap = current_roadmap
                    best_wallet_remainder = loop_wallet
                    best_final_profile = copy.deepcopy(loop_state_profile)
                    best_piece_costs = copy.deepcopy(piece_costs)

            status_text.markdown("**🏁 Running Final Before vs. After Win Probability Verification...**")
            _, after_win_pct, after_my_surv, after_opp_surv = evaluate_upgrade_matchup(build_modified_my_stats(best_final_profile), mc_precision)
            progress_bar.empty()
            status_text.empty()

            if best_overall_roadmap:
                st.success(f"🎯 Exhaustive Roadmap Compiled! Executed **{len(best_overall_roadmap)} total upgrade steps**.")
                st.markdown("### 📈 Before vs. After Upgrade Combat Impact")
                imp_c1, imp_c2, imp_c3, imp_c4 = st.columns(4)
                imp_c1.metric("Before Win Probability", f"{before_win_pct:.1f}%")
                imp_c2.metric("After Win Probability", f"{after_win_pct:.1f}%", f"{after_win_pct - before_win_pct:+.1f}% Win Chance")
                imp_c3.metric("Your Avg Survivors", f"{after_my_surv:,.0f}", f"{after_my_surv - before_my_surv:+,.0f} Troops")
                imp_c4.metric("Rival Avg Survivors", f"{after_opp_surv:,.0f}", f"{after_opp_surv - before_opp_surv:+,.0f} Enemy Troops", delta_color="inverse")

                total_hg_hammers = sum(sum(c.get("Forgehammer", 0) for c in best_piece_costs[t].values()) for t in ["infantry", "cavalry", "archer"])
                total_hg_mithril = sum(sum(c.get("Mithril", 0) for c in best_piece_costs[t].values()) for t in ["infantry", "cavalry", "archer"])
                total_hg_kvk_pts = (total_hg_hammers * 4000) + (total_hg_mithril * 40000)

                st.markdown("### 🏆 KvK Prep Event Value (Hero Gear)")
                kvk_h1, kvk_h2, kvk_h3 = st.columns(3)
                kvk_h1.metric("Total KvK Prep Points", f"{total_hg_kvk_pts:,.0f}")
                kvk_h2.metric("Best Prep Day", "Day 4 or Day 5", "Hero Dev / Power Boost", delta_color="off")
                kvk_h3.metric(
                    "Points Breakdown",
                    f"{total_hg_hammers:,} Hammers | {total_hg_mithril:,} Mithril",
                    "4k/Hammer · 40k/Mithril",
                    delta_color="off"
                )

                grouped_data = []
                for troop in ["infantry", "cavalry", "archer"]:
                    for slot in ["Helm", "Gloves", "Chest", "Boots"]:
                        old_s, new_s = current_profile[troop][slot], best_final_profile[troop][slot]
                        if old_s != new_s:
                            old_final = get_piece_effective_stat(**old_s)
                            new_final = get_piece_effective_stat(**new_s)
                            p_cost = best_piece_costs[troop][slot]
                            p_kvk = (p_cost.get("Forgehammer", 0) * 4000) + (p_cost.get("Mithril", 0) * 40000)
                            grouped_data.append({
                                "Gear Piece": f"{troop.capitalize()} {slot} ({stat_type_map[slot]})",
                                "Tier Change": f"{old_s['tier']} ➔ {new_s['tier']}" if old_s['tier'] != new_s['tier'] else "—",
                                "Level Change": f"{old_s['lvl']} ➔ {new_s['lvl']} (+{new_s['lvl'] - old_s['lvl']})" if old_s['lvl'] != new_s['lvl'] else "—",
                                "Mastery Change": f"{old_s['mastery']} ➔ {new_s['mastery']} (+{new_s['mastery'] - old_s['mastery']})" if old_s['mastery'] != new_s['mastery'] else "—",
                                "Total Cost Spent": ", ".join([f"{v:,.0f} {k}" for k, v in p_cost.items()]),
                                "Net Stat Gain": f"+{(new_final - old_final):.2f}% {stat_type_map[slot]}",
                                "KvK Prep Pts": f"{p_kvk:,.0f}" if p_kvk > 0 else "—"
                            })

                st.subheader("📋 Consolidated Gear Upgrade Plan")
                st.dataframe(pd.DataFrame(grouped_data), hide_index=True, use_container_width=True)

                with st.expander(f"📜 Chronological Step-by-Step Sequence ({len(best_overall_roadmap)} Steps)", expanded=False):
                    st.dataframe(pd.DataFrame([{
                        "Step #": idx_s, "Action": item["label"],
                        "Stat Gain": f"+{item['stat_delta']:.2f}% {stat_type_map[item['slot']]}",
                        "Material Cost": ", ".join([f"{v:,.0f} {k}" for k, v in item["cost"].items() if v > 0]),
                        "KvK Pts": f"{(item['cost'].get('Forgehammer', 0) * 4000 + item['cost'].get('Mithril', 0) * 40000):,.0f}"
                    } for idx_s, item in enumerate(best_overall_roadmap, 1)]), hide_index=True, use_container_width=True)


                st.markdown("#### 👛 Remaining Asset Reserves")
                rem_c1, rem_c2, rem_c3, rem_c4 = st.columns(4)
                rem_c1.metric("Remaining XP", f"{best_wallet_remainder['XP']:,.0f}")
                rem_c2.metric("Remaining Forgehammers", f"{best_wallet_remainder['Forgehammer']:,.0f}")
                rem_c3.metric("Remaining Mithril", f"{best_wallet_remainder['Mithril']:,.0f}")
                rem_c4.metric("Remaining Mythic Pieces", f"{best_wallet_remainder['Mythic Piece']:,.0f}")
            else:
                st.error("❌ Not enough materials in your inventory to afford any single valid upgrade.")


    # =========================================================================
    # --- TAB 4: SURGICAL CHARMS OPTIMIZER ---
    # =========================================================================
    with tab_charms:
        st.header("⚡ Surgical Charms Optimizer")
        st.caption("Uses your active Battle Context from the Hero Gear tab (syncable in 1 click from Battle Sim).")
        charm_atlas = load_charm_cost_atlas()

        c_main, c_side = st.columns([2, 1])
        with c_side:
            st.markdown("### 🎒 Charm Asset Inventory")
            inv_guides = st.number_input("Available Charm Guides", min_value=0, value=2500, step=100, key="ch_inv_guides")
            inv_designs = st.number_input("Available Charm Designs", min_value=0, value=300, step=25, key="ch_inv_designs")
            st.markdown("---")
            ch_precision = st.slider("Monte Carlo Pass Precision", 20, 250, 100, step=10, key="ch_precision_slider")

        with c_main:
            st.markdown("### 🔮 Current Charm Levels (0 - 22)")
            ch_col1, ch_col2, ch_col3 = st.columns(3)
            current_charms = {"infantry": [], "cavalry": [], "archer": []}

                        
            charm_names = charm_atlas["names"]
            max_charm_idx = len(charm_names) - 1

            with ch_col1:
                st.markdown("#### 🛡️ Infantry Charms")
                for i in range(6):
                    current_charms["infantry"].append(
                        st.selectbox(f"Infantry Slot #{i+1}", range(len(charm_names)), index=5, format_func=lambda x: charm_names[x], key=f"ch_inf_{i}")
                    )
            with ch_col2:
                st.markdown("#### 🏇 Cavalry Charms")
                for i in range(6):
                    current_charms["cavalry"].append(
                        st.selectbox(f"Cavalry Slot #{i+1}", range(len(charm_names)), index=4, format_func=lambda x: charm_names[x], key=f"ch_cav_{i}")
                    )
            with ch_col3:
                st.markdown("#### 🏹 Archer Charms")
                for i in range(6):
                    current_charms["archer"].append(
                        st.selectbox(f"Archer Slot #{i+1}", range(len(charm_names)), index=4, format_func=lambda x: charm_names[x], key=f"ch_arc_{i}")
                    )


            st.markdown("---")
            if st.button("🚀 Execute Exhaustive Charms Optimization", type="primary", use_container_width=True, key="ch_run_btn"):
                ch_progress = st.progress(0)
                ch_status = st.empty()

                ch_wallet = {"Guides": inv_guides, "Designs": inv_designs}
                running_charms = copy.deepcopy(current_charms)
                starting_levels = copy.deepcopy(current_charms)
                charms_roadmap = []
                accumulated_gains = {t: [0.0] * 6 for t in ["infantry", "cavalry", "archer"]}
                accumulated_costs = {t: [{"Guides": 0, "Designs": 0} for _ in range(6)] for t in ["infantry", "cavalry", "archer"]}
                accumulated_scores = {t: [0] * 6 for t in ["infantry", "cavalry", "archer"]}


                def get_class_charm_total_pct(charm_list):
                    return sum(sum(charm_atlas["deltas"][:lvl + 1]) for lvl in charm_list)

                def build_charm_modified_my_stats(charm_state):
                    my_stats_matrix = np.array([[my_ia, my_id, my_il, my_ih], [my_ca, my_cd, my_cl, my_ch], [my_aa, my_ad, my_al, my_ah]], dtype=float)
                    for r, troop in enumerate(["infantry", "cavalry", "archer"]):
                        delta_pct = get_class_charm_total_pct(charm_state[troop]) - get_class_charm_total_pct(starting_levels[troop])
                        my_stats_matrix[r, 2] += delta_pct
                        my_stats_matrix[r, 3] += delta_pct
                    return my_stats_matrix

                ch_status.markdown("**📊 Evaluating Baseline Matchup...**")
                base_my_stats = build_charm_modified_my_stats(starting_levels)
                base_score, ch_before_win, ch_before_my_surv, ch_before_opp_surv = evaluate_upgrade_matchup(base_my_stats, ch_precision)
                ch_progress.progress(0.20)

                charm_class_sensitivity = {}
                test_bump = 40.0
                for r, t_name in enumerate(["infantry", "cavalry", "archer"]):
                    bumped = np.copy(base_my_stats)
                    bumped[r, 2] += test_bump
                    bumped[r, 3] += test_bump
                    b_score, _, _, _ = evaluate_upgrade_matchup(bumped, ch_precision)
                    charm_class_sensitivity[t_name] = max(1.0, (b_score - base_score) / test_bump)
                    ch_progress.progress(0.20 + (0.15 * (r + 1)))

                action_step = 0
                while action_step < 1000:
                    action_step += 1
                    candidates = []
                    w_guides = 1.0 / (max(1, ch_wallet["Guides"]) ** 2)
                    w_designs = 1.0 / (max(1, ch_wallet["Designs"]) ** 2)

                    for troop in ["infantry", "cavalry", "archer"]:
                        for slot_idx, current_lvl in enumerate(running_charms[troop]):
                            if current_lvl >= max_charm_idx:
                                continue

                            target_lvl = current_lvl + 1
                            req_g = charm_atlas["guides"][target_lvl]
                            req_d = charm_atlas["designs"][target_lvl]
                            if ch_wallet["Guides"] >= req_g and ch_wallet["Designs"] >= req_d and (req_g > 0 or req_d > 0):
                                stat_delta = max(0.001, charm_atlas["deltas"][target_lvl])
                                eff = (stat_delta * charm_class_sensitivity[troop]) / max(1e-12, (req_g * w_guides) + (req_d * w_designs))
                                candidates.append({
                                    "troop": troop, "slot": slot_idx, "from_lvl": current_lvl, "next_lvl": target_lvl,
                                    "cost_g": req_g, "cost_d": req_d, "stat_delta": stat_delta, "efficiency": eff
                                })

                    if not candidates:
                        break
                    candidates.sort(key=lambda x: x["efficiency"], reverse=True)
                    winner = candidates[0]
                    ch_wallet["Guides"] -= winner["cost_g"]
                    ch_wallet["Designs"] -= winner["cost_d"]
                    running_charms[winner["troop"]][winner["slot"]] = winner["next_lvl"]
                    accumulated_gains[winner["troop"]][winner["slot"]] += winner["stat_delta"]
                    accumulated_costs[winner["troop"]][winner["slot"]]["Guides"] += winner["cost_g"]
                    accumulated_costs[winner["troop"]][winner["slot"]]["Designs"] += winner["cost_d"]
                    accumulated_scores[winner["troop"]][winner["slot"]] += charm_atlas["scores"][winner["next_lvl"]]
                    charms_roadmap.append(winner)

                ch_progress.progress(0.90)
                _, ch_after_win, ch_after_my_surv, ch_after_opp_surv = evaluate_upgrade_matchup(build_charm_modified_my_stats(running_charms), ch_precision)
                ch_progress.empty()
                ch_status.empty()

                if charms_roadmap:
                    st.success(f"🎯 Exhaustive Charm Roadmap Compiled! Executed **{len(charms_roadmap)} total charm upgrades**.")
                    c_imp1, c_imp2, c_imp3, c_imp4 = st.columns(4)
                    c_imp1.metric("Before Win Probability", f"{ch_before_win:.1f}%")
                    c_imp2.metric("After Win Probability", f"{ch_after_win:.1f}%", f"{ch_after_win - ch_before_win:+.1f}% Win Chance")
                    c_imp3.metric("Your Avg Survivors", f"{ch_after_my_surv:,.0f}", f"{ch_after_my_surv - ch_before_my_surv:+,.0f} Troops")
                    c_imp4.metric("Rival Avg Survivors", f"{ch_after_opp_surv:,.0f}", f"{ch_after_opp_surv - ch_before_opp_surv:+,.0f} Enemy Troops", delta_color="inverse")

                    total_ch_score = sum(sum(accumulated_scores[t]) for t in ["infantry", "cavalry", "archer"])
                    total_ch_kvk_pts = total_ch_score * 70

                    st.markdown("### 🏆 KvK Prep Event Value (Charms)")
                    kvk_c1, kvk_c2, kvk_c3 = st.columns(3)
                    kvk_c1.metric("Total KvK Prep Points", f"{total_ch_kvk_pts:,.0f}")
                    kvk_c2.metric("Charm Max Score Gained", f"+{total_ch_score:,.0f}", "70 pts per +1 Score", delta_color="off")
                    kvk_c3.metric("Best Prep Days", "Day 1, Day 3, or Day 4", "Construction / Skills / Hero Dev", delta_color="off")

                    consolidated_rows = []
                    for troop in ["infantry", "cavalry", "archer"]:
                        for slot_idx in range(6):
                            start_l, end_l = starting_levels[troop][slot_idx], running_charms[troop][slot_idx]
                            if start_l != end_l:
                                costs = accumulated_costs[troop][slot_idx]
                                sc_gain = accumulated_scores[troop][slot_idx]
                                consolidated_rows.append({
                                    "Charm Piece Target": f"{troop.capitalize()} Charm Slot #{slot_idx + 1}",
                                    "Level Transition": f"{charm_names[start_l]} ➔ {charm_names[end_l]} (+{end_l - start_l} steps)",
                                    "Total Resource Allocation": f"{costs['Guides']:,} Guides, {costs['Designs']:,} Designs",
                                    "Stat Gain Yield": f"+{accumulated_gains[troop][slot_idx]:.2f}% Leth & HP",
                                    "Charm Score": f"+{sc_gain:,}",
                                    "KvK Prep Pts": f"{sc_gain * 70:,.0f}"
                                })
                    st.subheader("📋 Consolidated Charm Upgrade Action Plan")
                    st.dataframe(pd.DataFrame(consolidated_rows), hide_index=True, use_container_width=True)


                    r_ch1, r_ch2 = st.columns(2)
                    r_ch1.metric("Remaining Charm Guides", f"{ch_wallet['Guides']:,}")
                    r_ch2.metric("Remaining Charm Designs", f"{ch_wallet['Designs']:,}")
                else:
                    st.error("❌ Not enough Charm Guides or Charm Designs to afford any single upgrade.")

    # =========================================================================
    # --- TAB 5: GOVERNOR GEAR OPTIMIZER ---
    # =========================================================================
    with tab_gov:
        st.header("👑 Governor Gear Optimizer")
        st.caption("Uses your active Battle Context from the Hero Gear tab (syncable in 1 click from Battle Sim).")
        gov_atlas = load_governor_gear_atlas()
        gov_names = gov_atlas["names"]

        gv_main, gv_side = st.columns([2, 1])
        with gv_side:
            st.markdown("### 🎒 Governor Assets")
            inv_satin = st.number_input("Available Satin", min_value=0, value=25000, step=1000, key="gv_inv_satin")
            inv_threads = st.number_input("Available Gilded Threads", min_value=0, value=1200, step=50, key="gv_inv_threads")
            inv_vision = st.number_input("Available Artisan's Vision", min_value=0, value=250, step=10, key="gv_inv_vision")
            st.markdown("---")
            gv_precision = st.slider("MC Pass Precision", 20, 250, 100, step=10, key="gv_precision_slider")

        with gv_main:
            st.markdown("### 📸 Auto-Scanner & Gear Assignment")

            def apply_gov_inputs():
                import cv2
                if st.session_state.get("gov_screenshot_uploader") is not None:
                    try:
                        img_pil = Image.open(st.session_state["gov_screenshot_uploader"]).convert('RGB')
                        img_np = np.array(img_pil)
                        h, w = img_np.shape[:2]

                        def analyze_item_crop_cv2(item_crop):
                            hsv_crop = cv2.cvtColor(item_crop, cv2.COLOR_RGB2HSV)
                            color_bounds = {
                                "Red":    [([0, 100, 100], [10, 255, 255]), ([160, 100, 100], [179, 255, 255])],
                                "Gold":   [([15, 100, 100], [35, 255, 255])],
                                "Green":  [([40, 50, 50], [85, 255, 255])],
                                "Blue":   [([90, 100, 100], [130, 255, 255])],
                                "Purple": [([135, 50, 50], [155, 255, 255])]
                            }
                            tier_scores = {}
                            for tier, bounds_list in color_bounds.items():
                                mask = np.zeros(hsv_crop.shape[:2], dtype=np.uint8)
                                for (lower, upper) in bounds_list:
                                    mask = cv2.bitwise_or(mask, cv2.inRange(hsv_crop, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)))
                                tier_scores[tier] = cv2.countNonZero(mask)
                            best_tier = max(tier_scores, key=tier_scores.get)
                            if tier_scores[best_tier] < 50:
                                best_tier = "Gold"

                            ch, cw = hsv_crop.shape[:2]
                            bottom_hsv = hsv_crop[int(ch * 0.6):, :]
                            star_mask = cv2.inRange(bottom_hsv, np.array([20, 150, 150], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))
                            contours, _ = cv2.findContours(star_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            stars = sum(1 for c in contours if cv2.contourArea(c) > (cw * ch * 0.001))
                            return best_tier, min(stars, 3)

                        def process_column_cv2(side):
                            x1 = int(w * 0.05) if side == "left" else int(w * 0.55)
                            x2 = int(w * 0.45) if side == "left" else int(w * 0.95)
                            y1, y2 = int(h * 0.15), int(h * 0.85)
                            col_img = img_np[y1:y2, x1:x2]
                            gray = cv2.cvtColor(col_img, cv2.COLOR_RGB2GRAY)
                            _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                            active_rows = np.where(np.sum(thresh == 255, axis=1) > (x2 - x1) * 0.2)[0]
                            if len(active_rows) == 0:
                                return [("Gold", 0)] * 3
                            segments = np.split(active_rows, np.where(np.diff(active_rows) > int(h * 0.03))[0] + 1)
                            segments = sorted([s for s in segments if len(s) > int(h * 0.05)], key=len, reverse=True)[:3]
                            segments = sorted(segments, key=lambda s: s[0])
                            results = [analyze_item_crop_cv2(col_img[s[0]:s[-1], :]) for s in segments]
                            while len(results) < 3:
                                results.append(("Gold", 0))
                            return results

                        left_res = process_column_cv2("left")
                        right_res = process_column_cv2("right")

                        def set_tier(troop, piece_idx, res_tuple):
                            t_name = f"{res_tuple[0]} {res_tuple[1]}★"
                            if t_name in gov_names:
                                st.session_state[f"gv_{troop}_{piece_idx}"] = gov_names.index(t_name)

                        set_tier("cav", 0, left_res[0]); set_tier("inf", 0, left_res[1]); set_tier("arc", 0, left_res[2])
                        set_tier("cav", 1, right_res[0]); set_tier("inf", 1, right_res[1]); set_tier("arc", 1, right_res[2])
                        st.session_state["gov_toast"] = "📸 OpenCV Contour Analysis Complete!"
                    except Exception as e:
                        st.session_state["gov_toast"] = f"⚠️ Image processing error: {e}"
                else:
                    global_tier = st.session_state.get("gv_global_set")
                    if global_tier in gov_names:
                        target_idx = gov_names.index(global_tier)
                        for troop in ['inf', 'cav', 'arc']:
                            for piece in [0, 1]:
                                st.session_state[f"gv_{troop}_{piece}"] = target_idx
                        st.session_state["gov_toast"] = f"✅ Globally applied {global_tier} to all slots."

            act_c1, act_c2, act_c3 = st.columns([1.5, 2, 1.5])
            with act_c1:
                st.selectbox("Set all to:", gov_names, index=15, key="gv_global_set")
            with act_c2:
                st.file_uploader("Upload screenshot", type=["png", "jpg", "jpeg"], label_visibility="collapsed", key="gov_screenshot_uploader")
            with act_c3:
                st.button("Apply to Inputs", type="primary", use_container_width=True, on_click=apply_gov_inputs)

            if "gov_toast" in st.session_state:
                msg = st.session_state.pop("gov_toast")
                st.error(msg) if "⚠️" in msg else st.success(msg)

            st.markdown("---")
            current_gov = {"infantry": [], "cavalry": [], "archer": []}

            for label, code, icon in [("Cavalry", "cav", "🏇"), ("Infantry", "inf", "🛡️"), ("Archery", "arc", "🏹")]:
                full_key = "archer" if code == "arc" else ("cavalry" if code == "cav" else "infantry")
                r_c1, r_c2 = st.columns(2)
                with r_c1:
                    with st.container(border=True):
                        st.markdown(f"{icon} **{label} 1**")
                        lvl_0 = st.selectbox("Tier", range(len(gov_names)), format_func=lambda x: gov_names[x], key=f"gv_{code}_0", label_visibility="collapsed")
                        st.caption(f"Current Stat: {sum(gov_atlas['deltas'][:lvl_0+1]):.2f}%")
                with r_c2:
                    with st.container(border=True):
                        st.markdown(f"{icon} **{label} 2**")
                        lvl_1 = st.selectbox("Tier", range(len(gov_names)), format_func=lambda x: gov_names[x], key=f"gv_{code}_1", label_visibility="collapsed")
                        st.caption(f"Current Stat: {sum(gov_atlas['deltas'][:lvl_1+1]):.2f}%")
                current_gov[full_key] = [lvl_0, lvl_1]

            st.markdown("---")
            if st.button("🚀 Execute Exhaustive Governor Matrix Optimization", type="primary", use_container_width=True, key="gv_run_btn"):
                gv_progress = st.progress(0)
                gv_status = st.empty()

                gv_wallet = {"Satin": inv_satin, "Threads": inv_threads, "Vision": inv_vision}
                running_gov = copy.deepcopy(current_gov)
                starting_gov = copy.deepcopy(current_gov)
                gov_roadmap = []
                accumulated_gains = {t: [0.0, 0.0] for t in ["infantry", "cavalry", "archer"]}
                accumulated_costs = {t: [{"Satin": 0, "Threads": 0, "Vision": 0} for _ in range(2)] for t in ["infantry", "cavalry", "archer"]}
                accumulated_scores = {t: [0, 0] for t in ["infantry", "cavalry", "archer"]}


                def get_gov_set_bonuses(gov_state):
                    all_6 = list(gov_state["infantry"]) + list(gov_state["cavalry"]) + list(gov_state["archer"])
                    sorted_desc = sorted(all_6, reverse=True)
                    tier_3pc, tier_6pc = sorted_desc[2], sorted_desc[5]
                    bonus_3pc_def = gov_atlas["set_bonuses"][tier_3pc]
                    bonus_6pc_atk = gov_atlas["set_bonuses"][tier_6pc]
                    return tier_3pc, tier_6pc, bonus_3pc_def, bonus_6pc_atk, all_6

                def build_gov_modified_my_stats(gov_state):
                    my_stats_matrix = np.array([
                        [my_ia, my_id, my_il, my_ih],
                        [my_ca, my_cd, my_cl, my_ch],
                        [my_aa, my_ad, my_al, my_ah]
                    ], dtype=float)
                    _, _, old_3pc_def, old_6pc_atk, _ = get_gov_set_bonuses(starting_gov)
                    _, _, new_3pc_def, new_6pc_atk, _ = get_gov_set_bonuses(gov_state)
                    d_6pc_atk = new_6pc_atk - old_6pc_atk
                    d_3pc_def = new_3pc_def - old_3pc_def

                    for r, troop in enumerate(["infantry", "cavalry", "archer"]):
                        old_base = sum(gov_atlas["deltas"][:starting_gov[troop][0] + 1]) + sum(gov_atlas["deltas"][:starting_gov[troop][1] + 1])
                        new_base = sum(gov_atlas["deltas"][:gov_state[troop][0] + 1]) + sum(gov_atlas["deltas"][:gov_state[troop][1] + 1])
                        base_delta = new_base - old_base
                        my_stats_matrix[r, 0] += base_delta + d_6pc_atk  # Attack + 6pc Set
                        my_stats_matrix[r, 1] += base_delta + d_3pc_def  # Defense + 3pc Set
                    return my_stats_matrix

                gv_status.markdown("**📊 Evaluating Baseline Matchup...**")
                base_my_stats = build_gov_modified_my_stats(starting_gov)
                base_score, gv_before_win, gv_before_my_surv, gv_before_opp_surv = evaluate_upgrade_matchup(base_my_stats, gv_precision)
                gv_progress.progress(0.15)

                gv_status.markdown("**🧭 Measuring Attack & Defense Gradients per Class...**")
                gov_atk_sens, gov_def_sens = {}, {}
                test_bump = 30.0
                for r, t_name in enumerate(["infantry", "cavalry", "archer"]):
                    bumped_atk = np.copy(base_my_stats)
                    bumped_atk[r, 0] += test_bump
                    b_atk_sc, _, _, _ = evaluate_upgrade_matchup(bumped_atk, gv_precision)
                    gov_atk_sens[t_name] = max(0.5, (b_atk_sc - base_score) / test_bump)

                    bumped_def = np.copy(base_my_stats)
                    bumped_def[r, 1] += test_bump
                    b_def_sc, _, _, _ = evaluate_upgrade_matchup(bumped_def, gv_precision)
                    gov_def_sens[t_name] = max(0.5, (b_def_sc - base_score) / test_bump)
                    gv_progress.progress(0.15 + (0.15 * (r + 1)))

                total_army_atk_sens = sum(gov_atk_sens.values())
                total_army_def_sens = sum(gov_def_sens.values())
                max_tier_idx = len(gov_names) - 1

                action_step = 0
                while action_step < 1000:
                    action_step += 1
                    candidates = []
                    w_satin = 1.0 / (max(1, gv_wallet["Satin"]) ** 2)
                    w_threads = 1.0 / (max(1, gv_wallet["Threads"]) ** 2)
                    w_vision = 1.0 / (max(1, gv_wallet["Vision"]) ** 2)

                    curr_3pc, curr_6pc, curr_3pc_def, curr_6pc_atk, all_6_curr = get_gov_set_bonuses(running_gov)

                    for troop in ["infantry", "cavalry", "archer"]:
                        class_base_sens = gov_atk_sens[troop] + gov_def_sens[troop]
                        for slot_idx, current_lvl in enumerate(running_gov[troop]):
                            if current_lvl >= max_tier_idx:
                                continue
                            target_lvl = current_lvl + 1
                            req_s, req_t, req_v = gov_atlas["satin"][target_lvl], gov_atlas["threads"][target_lvl], gov_atlas["vision"][target_lvl]
                            if gv_wallet["Satin"] >= req_s and gv_wallet["Threads"] >= req_t and gv_wallet["Vision"] >= req_v and (req_s + req_t + req_v > 0):
                                test_gov = copy.deepcopy(running_gov)
                                test_gov[troop][slot_idx] = target_lvl
                                _, _, new_3pc_def, new_6pc_atk, _ = get_gov_set_bonuses(test_gov)

                                base_piece_delta = max(0.001, gov_atlas["deltas"][target_lvl])
                                exact_3pc_delta = max(0.0, new_3pc_def - curr_3pc_def)
                                exact_6pc_delta = max(0.0, new_6pc_atk - curr_6pc_atk)

                                lookahead_3pc = 0.0
                                if exact_3pc_delta == 0.0 and current_lvl == curr_3pc:
                                    jump_3 = max(0.0, gov_atlas["set_bonuses"][target_lvl] - curr_3pc_def)
                                    if jump_3 > 0:
                                        lookahead_3pc = jump_3 / float(max(1, 3 - sum(1 for x in all_6_curr if x >= target_lvl)))

                                lookahead_6pc = 0.0
                                if exact_6pc_delta == 0.0 and current_lvl == curr_6pc:
                                    jump_6 = max(0.0, gov_atlas["set_bonuses"][target_lvl] - curr_6pc_atk)
                                    if jump_6 > 0:
                                        lookahead_6pc = jump_6 / float(max(1, sum(1 for x in all_6_curr if x == curr_6pc)))

                                combat_gain = (
                                    (base_piece_delta * class_base_sens)
                                    + ((exact_3pc_delta + lookahead_3pc) * total_army_def_sens)
                                    + ((exact_6pc_delta + lookahead_6pc) * total_army_atk_sens)
                                )
                                eff = combat_gain / max(1e-12, (req_s * w_satin) + (req_t * w_threads) + (req_v * w_vision))
                                candidates.append({
                                    "troop": troop, "slot": slot_idx, "from_lvl": current_lvl, "next_lvl": target_lvl,
                                    "cost_s": req_s, "cost_t": req_t, "cost_v": req_v,
                                    "base_delta": base_piece_delta, "efficiency": eff
                                })

                    if not candidates:
                        break
                    candidates.sort(key=lambda x: x["efficiency"], reverse=True)
                    winner = candidates[0]
                    gv_wallet["Satin"] -= winner["cost_s"]
                    gv_wallet["Threads"] -= winner["cost_t"]
                    gv_wallet["Vision"] -= winner["cost_v"]
                    running_gov[winner["troop"]][winner["slot"]] = winner["next_lvl"]
                    accumulated_gains[winner["troop"]][winner["slot"]] += winner["base_delta"]
                    accumulated_costs[winner["troop"]][winner["slot"]]["Satin"] += winner["cost_s"]
                    accumulated_costs[winner["troop"]][winner["slot"]]["Threads"] += winner["cost_t"]
                    accumulated_costs[winner["troop"]][winner["slot"]]["Vision"] += winner["cost_v"]
                    accumulated_scores[winner["troop"]][winner["slot"]] += gov_atlas["score_deltas"][winner["next_lvl"]]
                    gov_roadmap.append(winner)

                gv_progress.progress(0.90)
                _, gv_after_win, gv_after_my_surv, gv_after_opp_surv = evaluate_upgrade_matchup(build_gov_modified_my_stats(running_gov), gv_precision)
                gv_progress.empty()
                gv_status.empty()

                if gov_roadmap:
                    st.success(f"🎯 Exhaustive Governor Gear Roadmap Compiled! Executed **{len(gov_roadmap)} total tier upgrades**.")
                    g_imp1, g_imp2, g_imp3, g_imp4 = st.columns(4)
                    g_imp1.metric("Before Win Probability", f"{gv_before_win:.1f}%")
                    g_imp2.metric("After Win Probability", f"{gv_after_win:.1f}%", f"{gv_after_win - gv_before_win:+.1f}% Win Chance")
                    g_imp3.metric("Your Avg Survivors", f"{gv_after_my_surv:,.0f}", f"{gv_after_my_surv - gv_before_my_surv:+,.0f} Troops")
                    g_imp4.metric("Rival Avg Survivors", f"{gv_after_opp_surv:,.0f}", f"{gv_after_opp_surv - gv_before_opp_surv:+,.0f} Enemy Troops", delta_color="inverse")

                    total_gv_score = sum(sum(accumulated_scores[t]) for t in ["infantry", "cavalry", "archer"])
                    total_gv_kvk_pts = total_gv_score * 36

                    st.markdown("### 🏆 KvK Prep Event Value (Governor Gear)")
                    kvk_g1, kvk_g2, kvk_g3 = st.columns(3)
                    kvk_g1.metric("Total KvK Prep Points", f"{total_gv_kvk_pts:,.0f}")
                    kvk_g2.metric("Gov Gear Max Score Gained", f"+{total_gv_score:,.0f}", "36 pts per +1 Score", delta_color="off")
                    kvk_g3.metric("Best Prep Day", "Day 5 ONLY", "Power Boost — Hold Satin/Threads/Vision!", delta_color="off")

                    consolidated_rows = []
                    for troop in ["infantry", "cavalry", "archer"]:
                        for slot_idx in range(2):
                            start_l, end_l = starting_gov[troop][slot_idx], running_gov[troop][slot_idx]
                            if start_l != end_l:
                                costs = accumulated_costs[troop][slot_idx]
                                sc_gain = accumulated_scores[troop][slot_idx]
                                c_parts = [f"{costs['Satin']:,} Satin"]
                                if costs['Threads'] > 0: c_parts.append(f"{costs['Threads']:,} Threads")
                                if costs['Vision'] > 0: c_parts.append(f"{costs['Vision']:,} Vision")
                                consolidated_rows.append({
                                    "Target Piece": f"{troop.capitalize()} Piece #{slot_idx + 1}",
                                    "Tier Jump": f"{gov_names[start_l]} ➔ {gov_names[end_l]} (+{end_l - start_l} Tiers)",
                                    "Required Resources": ", ".join(c_parts),
                                    "Base Stat Yield": f"+{accumulated_gains[troop][slot_idx]:.2f}% Atk & Def",
                                    "Gear Score": f"+{sc_gain:,}",
                                    "KvK Prep Pts": f"{sc_gain * 36:,.0f}"
                                })
                    st.subheader("📋 Consolidated Governor Upgrade Action Plan")
                    st.dataframe(pd.DataFrame(consolidated_rows), hide_index=True, use_container_width=True)

                    old_3pc, old_6pc, old_3def, old_6atk, _ = get_gov_set_bonuses(starting_gov)
                    new_3pc, new_6pc, new_3def, new_6atk, _ = get_gov_set_bonuses(running_gov)
                    if new_3def > old_3def or new_6atk > old_6atk:
                        st.success(
                            f"⚡ All-Troop Set Bonuses Upgraded — "
                            f"**3pc Defense:** +{old_3def:.1f}% ➔ **+{new_3def:.1f}%** ({gov_names[new_3pc]}) | "
                            f"**6pc Attack:** +{old_6atk:.1f}% ➔ **+{new_6atk:.1f}%** ({gov_names[new_6pc]})"
                        )
                    else:
                        st.info(
                            f"Active Set Thresholds: **3pc Defense @ {gov_names[new_3pc]} (+{new_3def:.1f}%)** | "
                            f"**6pc Attack @ {gov_names[new_6pc]} (+{new_6atk:.1f}%)**"
                        )

                    r_g1, r_g2, r_g3 = st.columns(3)
                    r_g1.metric("Remaining Satin", f"{gv_wallet['Satin']:,}")
                    r_g2.metric("Remaining Threads", f"{gv_wallet['Threads']:,}")
                    r_g3.metric("Remaining Vision", f"{gv_wallet['Vision']:,}")
                else:
                    st.error("❌ Not enough Satin, Threads, or Vision to afford any single tier upgrade.")

                    # =========================================================================
       # =========================================================================
    # --- TAB 2: MULTI-SCENARIO META GAUNTLET & PURCHASE PRIORITIZER ---
    # =========================================================================
    with tab_store:
        st.header("🎯 Upgrade & Purchase Prioritizer")
        st.caption("Blends combat stat gradients across a 3-Scenario Meta Gauntlet (or your single Tab 1 matchup) to rank what to upgrade and buy in shops.")

        # --- GAUNTLET MODE & WEIGHT CONTROLS ---
        use_gauntlet = st.toggle(
            "⚔️ Enable 3-Scenario Meta Gauntlet (Prevents Single-Matchup Overfitting)",
            value=True,
            key="prio_use_gauntlet",
            help="Averages normalized 3x4 stat gradients across your Active Tab 1 Fight, a Role-Flipped Peer, and a Whale Stress Test."
        )

        if use_gauntlet:
            wc1, wc2, wc3 = st.columns(3)
            w_s1 = wc1.slider("1️⃣ Active Tab 1 Matchup Weight", 0, 100, 40, step=5, key="prio_w_s1")
            w_s2 = wc2.slider("2️⃣ Role-Flipped Peer Weight", 0, 100, 40, step=5, key="prio_w_s2")
            w_s3 = wc3.slider("3️⃣ Whale Stress Test Weight", 0, 100, 20, step=5, key="prio_w_s3")

            w_sum = w_s1 + w_s2 + w_s3
            if w_sum == 0:
                eff_w = [1.0, 0.0, 0.0]
                st.warning("All weights are 0 — defaulting to 100% Active Tab 1 Matchup.")
            else:
                eff_w = [w_s1 / float(w_sum), w_s2 / float(w_sum), w_s3 / float(w_sum)]
                st.caption(
                    f"Effective Blend: **{eff_w[0]*100:.0f}%** Active Tab 1 | "
                    f"**{eff_w[1]*100:.0f}%** Role-Flipped Peer | "
                    f"**{eff_w[2]*100:.0f}%** Whale Stress Test"
                )

            with st.expander("⚙️ Gauntlet Preset Tuning (Whale Multiplier & Meta Ratios)", expanded=False):
                gt1, gt2, gt3 = st.columns(3)
                st.markdown("**Role-Specific Lead Hero Trios (Uses Stars & Widgets from Hero Roster)**")
                ga_c1, ga_c2, ga_c3 = st.columns(3)
                g_atk_h1 = ga_c1.selectbox("Rally Attack Inf", infantry_heroes, index=infantry_heroes.index(my_h1) if my_h1 in infantry_heroes else 0, key="prio_atk_h1")
                g_atk_h2 = ga_c2.selectbox("Rally Attack Cav", cavalry_heroes, index=cavalry_heroes.index(my_h2) if my_h2 in cavalry_heroes else 0, key="prio_atk_h2")
                g_atk_h3 = ga_c3.selectbox("Rally Attack Arc", archer_heroes, index=archer_heroes.index(my_h3) if my_h3 in archer_heroes else 0, key="prio_atk_h3")

                gd_c1, gd_c2, gd_c3 = st.columns(3)
                g_def_h1 = gd_c1.selectbox("Garrison Defense Inf", infantry_heroes, index=infantry_heroes.index(my_h1) if my_h1 in infantry_heroes else 0, key="prio_def_h1")
                g_def_h2 = gd_c2.selectbox("Garrison Defense Cav", cavalry_heroes, index=cavalry_heroes.index(my_h2) if my_h2 in cavalry_heroes else 0, key="prio_def_h2")
                g_def_h3 = gd_c3.selectbox("Garrison Defense Arc", archer_heroes, index=archer_heroes.index(my_h3) if my_h3 in archer_heroes else 0, key="prio_def_h3")

                whale_mult = gt1.slider("Whale Opponent Stat Multiplier", 1.05, 1.50, 1.20, step=0.05, key="prio_whale_mult")
                whale_role_choice = gt2.selectbox(
                    "Whale Scenario Role",
                    ["Same as Active Tab 1", "Garrison Defender", "Rally Attacker"],
                    index=0,
                    key="prio_whale_role"
                )
                ratio_preset = gt3.selectbox(
                    "Peer / Whale Meta Ratios (Atk / Def)",
                    ["50/10/40 Atk · 60/20/20 Def", "50/20/30 Atk · 50/20/30 Def", "48/4/48 Atk · 60/20/20 Def"],
                    index=0,
                    key="prio_ratio_preset"
                )
        else:
            eff_w = [1.0, 0.0, 0.0]
            g_atk_h1, g_atk_h2, g_atk_h3 = my_h1, my_h2, my_h3
            g_def_h1, g_def_h2, g_def_h3 = my_h1, my_h2, my_h3
            whale_mult = 1.20
            whale_role_choice = "Same as Active Tab 1"
            ratio_preset = "50/10/40 Atk · 60/20/20 Def"


        st.markdown("---")
        opt_c1, opt_c2 = st.columns([1.4, 1])
        with opt_c1:
            sim_bag_dump = st.checkbox(
                "🎒 Simulate Current Bag Dump First (Project Post-KvK Priorities)",
                value=False,
                key="prio_sim_dump",
                help="Simulates spending your current Tabs 3–5 bags in memory, updates your 12 stats with the projected gains, and ranks what to buy NEXT—without modifying your real gear."
            )
            skip_conquest_gates = st.checkbox(
                "Skip Conquest-only Red gates (Lv 139 ➔ 140 & 179 ➔ 180) during simulated dump",
                value=True,
                disabled=not sim_bag_dump,
                key="prio_skip_conq"
            )
        with opt_c2:
            default_mc = 40 if use_gauntlet else 60
            prio_mc_runs = st.slider("Simulation Precision (MC Runs / Scenario)", 10, 200, default_mc, step=10, key="prio_mc_runs")

        btn_label = "🚀 Simulate Bag Dump ➔ Find Post-Dump Priorities" if sim_bag_dump else "🚀 Find My Top Purchase Priorities"
        run_prio = st.button(btn_label, type="primary", use_container_width=True, key="run_prio_btn")

        if run_prio:
            def _piece_eff_stat(tier, lvl, mastery):
                return (get_hero_gear_stat(tier, lvl) * 100.0) * (1.0 + (mastery * 0.10))

            def _imbuement_exp_bonuses(tier, lvl, slot):
                if tier != "Red":
                    return 0.0, 0.0
                atk_b, def_b = 0.0, 0.0
                if slot in ["Helm", "Chest"]:
                    if lvl >= 120: atk_b += 20.0
                    if lvl >= 160: def_b += 30.0
                    if lvl >= 200: atk_b += 50.0
                else:
                    if lvl >= 120: def_b += 20.0
                    if lvl >= 160: atk_b += 30.0
                    if lvl >= 200: atk_b += 50.0
                return atk_b, def_b

            # Parse selected meta ratios for Scenarios 2 & 3
            if ratio_preset.startswith("50/10/40"):
                atk_rat, def_rat = (0.50, 0.10, 0.40), (0.60, 0.20, 0.20)
            elif ratio_preset.startswith("48/4/48"):
                atk_rat, def_rat = (0.48, 0.04, 0.48), (0.60, 0.20, 0.20)
            else:
                atk_rat, def_rat = (0.50, 0.20, 0.30), (0.50, 0.20, 0.30)

            def _safe_joiners(preferred_list):
                return [h if h in hero_db else "None" for h in preferred_list]

            meta_atk_joiners = _safe_joiners(["Chenko", "Chenko", "Amane", "Amane"])
            meta_def_joiners = _safe_joiners(["Howard", "Howard", "Gordon", "Gordon"])

            troop_list = ["infantry", "cavalry", "archer"]
            stat_type_map = {"Helm": "Lethality", "Gloves": "Health", "Chest": "Health", "Boots": "Lethality"}

            # Snapshot live state (never mutates session_state widgets)
            orig_mat = np.array([
                [my_ia, my_id, my_il, my_ih],
                [my_ca, my_cd, my_cl, my_ch],
                [my_aa, my_ad, my_al, my_ah]
            ], dtype=float)
            opp_orig_mat = np.array([
                [opp_ia, opp_id, opp_il, opp_ih],
                [opp_ca, opp_cd, opp_cl, opp_ch],
                [opp_aa, opp_ad, opp_al, opp_ah]
            ], dtype=float)
            active_mat = np.copy(orig_mat)

            my_total_tr = max(100000, int(my_inf + my_cav + my_arc))
            opp_total_tr = max(100000, int(opp_inf + opp_cav + opp_arc))
            flipped_role = "Garrison Defender" if opt_role == "Rally Attacker" else "Rally Attacker"
            whale_role = opt_role if whale_role_choice == "Same as Active Tab 1" else whale_role_choice

            def _split_troops(total_cnt, ratio_tup):
                return [int(total_cnt * ratio_tup[0]), int(total_cnt * ratio_tup[1]), int(total_cnt * ratio_tup[2])]

            # Build the 3 Gauntlet Scenario Definitions (anchored to orig_mat so benchmarks stay fixed during bag dump)
            gauntlet_scenarios = [
                {
                    "name": f"1. Active Tab 1 ({opt_role})",
                    "weight": eff_w[0],
                    "role": opt_role,
                    "my_troops": [my_inf, my_cav, my_arc],
                    "my_joiners": [my_j1, my_j2, my_j3, my_j4],
                    "opp_troops": [opp_inf, opp_cav, opp_arc],
                    "opp_stats": opp_orig_mat,
                    "opp_tier": opp_tier,
                    "opp_tg": opp_tg,
                    "opp_leads": [opp_h1, opp_h2, opp_h3],
                    "opp_widgets": [opp_w1, opp_w2, opp_w3, 0, 0, 0, 0],
                    "opp_joiners": [opp_j1, opp_j2, opp_j3, opp_j4],
                },
                {
                    "name": f"2. Role-Flipped Peer ({flipped_role})",
                    "weight": eff_w[1],
                    "role": flipped_role,
                    "my_troops": _split_troops(my_total_tr, def_rat if flipped_role == "Garrison Defender" else atk_rat),
                    "my_joiners": meta_def_joiners if flipped_role == "Garrison Defender" else meta_atk_joiners,
                    "opp_troops": _split_troops(my_total_tr, atk_rat if flipped_role == "Garrison Defender" else def_rat),
                    "opp_stats": np.copy(orig_mat),
                    "opp_tier": my_tier,
                    "opp_tg": my_tg,
                    "opp_leads": [my_h1, my_h2, my_h3],
                    "opp_widgets": [my_w1, my_w2, my_w3, 0, 0, 0, 0],
                    "opp_joiners": meta_atk_joiners if flipped_role == "Garrison Defender" else meta_def_joiners,
                },
                {
                    "name": f"3. Whale Stress Test ({whale_mult:.2f}× · {whale_role})",
                    "weight": eff_w[2],
                    "role": whale_role,
                    "my_troops": _split_troops(my_total_tr, def_rat if whale_role == "Garrison Defender" else atk_rat),
                    "my_joiners": meta_def_joiners if whale_role == "Garrison Defender" else meta_atk_joiners,
                    "opp_troops": _split_troops(max(my_total_tr, opp_total_tr), atk_rat if whale_role == "Garrison Defender" else def_rat),
                    "opp_stats": orig_mat * float(whale_mult),
                    "opp_tier": max(my_tier, opp_tier),
                    "opp_tg": max(my_tg, opp_tg),
                    "opp_leads": [opp_h1, opp_h2, opp_h3],
                    "opp_widgets": [10, 10, 10, 0, 0, 0, 0],
                    "opp_joiners": meta_atk_joiners if whale_role == "Garrison Defender" else meta_def_joiners,
                },
            ]

            base_my_leads = [my_h1, my_h2, my_h3]
            base_my_wids = [my_w1, my_w2, my_w3]
            base_my_stars = [get_roster_hero(h, w)[0] for h, w in zip(base_my_leads, base_my_wids)]
            my_rep_flag = bool(st.session_state.get("g_my_from_report", True))
            opp_rep_flag = bool(st.session_state.get("g_opp_from_report", True))

            base_my_scenario = 'rally' if opt_role == "Rally Attacker" else 'garrison'

            def _eval_scenario(sc_cfg, stats_mat, runs_n):
                is_active_tab1 = sc_cfg["name"].startswith("1.")
                if is_active_tab1:
                    use_leads = base_my_leads
                    use_wids = base_my_wids + [0, 0, 0, 0]
                    use_stars = [s[0] for s in base_my_stars]
                    use_stats = stats_mat
                    inc_w = my_rep_flag
                    inc_act = my_rep_flag
                else:
                    use_leads = [g_atk_h1, g_atk_h2, g_atk_h3] if sc_cfg["role"] == "Rally Attacker" else [g_def_h1, g_def_h2, g_def_h3]
                    n_stars, n_wids = [], []
                    for h in use_leads:
                        st_tup, w_lvl = get_roster_hero(h, 10)
                        n_stars.append(st_tup)
                        n_wids.append(w_lvl)
                    use_stats = swap_lead_heroes_stats(
                        stats_mat, base_my_leads, base_my_stars, base_my_wids,
                        use_leads, n_stars, n_wids, hero_db,
                        stats_include_baseline=my_rep_flag, base_scenario=base_my_scenario
                    )
                    use_wids = n_wids + [0, 0, 0, 0]
                    use_stars = [s[0] for s in n_stars]
                    inc_w = True
                    inc_act = False

                my_m = TroopSide(
                    sc_cfg["my_troops"], use_stats,
                    use_leads, sc_cfg["my_joiners"],
                    my_tier, my_tg, use_wids,
                    stats_include_widgets=inc_w, leader_stars=use_stars, stats_include_active_widgets=inc_act
                )

                opp_m = TroopSide(
                    sc_cfg["opp_troops"], sc_cfg["opp_stats"],
                    sc_cfg["opp_leads"], sc_cfg["opp_joiners"],
                    sc_cfg["opp_tier"], sc_cfg["opp_tg"], sc_cfg["opp_widgets"],
                    stats_include_widgets=opp_rep_flag if is_active_tab1 else True
                )
                att_s = my_m if sc_cfg["role"] == "Rally Attacker" else opp_m
                def_s = opp_m if sc_cfg["role"] == "Rally Attacker" else my_m

                wins, my_surv_t, opp_surv_t = 0, 0.0, 0.0
                for run_idx in range(runs_n):
                    np.random.seed(42 + run_idx)
                    fg, lgs = kingshot_multirally_sim2([att_s.clone()], def_s.clone())
                    a_rem = float(np.sum(lgs[0]["attacker_surviving"]))
                    d_rem = float(np.sum(fg.troops))
                    if sc_cfg["role"] == "Rally Attacker":
                        my_surv_t += a_rem
                        opp_surv_t += d_rem
                        if d_rem <= 0:
                            wins += 1
                    else:
                        my_surv_t += d_rem
                        opp_surv_t += a_rem
                        if d_rem > 0:
                            wins += 1

                win_p = (wins / float(runs_n)) * 100.0
                avg_my = my_surv_t / float(runs_n)
                avg_opp = opp_surv_t / float(runs_n)
                score = (win_p * 500.0) + avg_my - avg_opp
                return score, win_p, avg_my, avg_opp


            def _measure_gauntlet_grads(stats_mat, runs_n, prog_bar=None, prog_start=0.0, prog_span=1.0):
                active_scs = [sc for sc in gauntlet_scenarios if sc["weight"] > 0.0]
                blended_g = np.zeros((3, 4), dtype=float)
                per_sc_metrics = []
                per_sc_grads = {}
                bump = 30.0
                total_steps = max(1, len(active_scs) * 13)
                step_done = 0

                for sc in active_scs:
                    b_sc, b_win, b_my, b_opp = _eval_scenario(sc, stats_mat, runs_n)
                    step_done += 1
                    if prog_bar is not None:
                        prog_bar.progress(min(1.0, prog_start + prog_span * (step_done / float(total_steps))))

                    raw_g = np.zeros((3, 4), dtype=float)
                    for r_i in range(3):
                        for c_i in range(4):
                            test_m = np.copy(stats_mat)
                            test_m[r_i, c_i] += bump
                            sc_val, _, _, _ = _eval_scenario(sc, test_m, runs_n)
                            raw_g[r_i, c_i] = max(0.5, (sc_val - b_sc) / bump)
                            step_done += 1
                            if prog_bar is not None:
                                prog_bar.progress(min(1.0, prog_start + prog_span * (step_done / float(total_steps))))

                    # Normalize each scenario's 3x4 matrix by its mean before blending (mean = 100.0)
                    mean_g = max(1e-6, float(np.mean(raw_g)))
                    norm_g = (raw_g / mean_g) * 100.0
                    blended_g += sc["weight"] * norm_g

                    per_sc_grads[sc["name"]] = norm_g
                    per_sc_metrics.append({
                        "Scenario": sc["name"],
                        "Weight": f"{sc['weight']*100:.0f}%",
                        "w": sc["weight"],
                        "win": b_win,
                        "my_surv": b_my,
                        "opp_surv": b_opp,
                    })

                w_win = sum(m["w"] * m["win"] for m in per_sc_metrics)
                w_my = sum(m["w"] * m["my_surv"] for m in per_sc_metrics)
                w_opp = sum(m["w"] * m["opp_surv"] for m in per_sc_metrics)
                return blended_g, w_win, w_my, w_opp, per_sc_metrics, per_sc_grads

            active_hg = copy.deepcopy({
                "infantry": {"Helm": inf_helm, "Gloves": inf_gloves, "Chest": inf_chest, "Boots": inf_boots},
                "cavalry":  {"Helm": cav_helm, "Gloves": cav_gloves, "Chest": cav_chest, "Boots": cav_boots},
                "archer":   {"Helm": arc_helm, "Gloves": arc_gloves, "Chest": arc_chest, "Boots": arc_boots},
            })
            active_charms = copy.deepcopy(current_charms)
            active_gov = copy.deepcopy(current_gov)
            dump_summary = None

            p_bar = st.progress(0)
            p_msg = st.empty()
            p_msg.markdown("**🧭 Sweeping combat stat gradients across active Gauntlet scenarios...**")

            grads, before_win, before_my, before_opp, before_sc_list, per_sc_grads = _measure_gauntlet_grads(
                active_mat, int(prio_mc_runs), p_bar, 0.0, 0.45 if sim_bag_dump else 0.95
            )

            if sim_bag_dump:
                p_msg.markdown("**🎒 Simulating Tabs 3–5 Bag Dump in memory...**")
                orig_hg = copy.deepcopy(active_hg)
                orig_charms = copy.deepcopy(active_charms)
                orig_gov = copy.deepcopy(active_gov)

                # ---------------------------------------------------------
                # 1. SIMULATE HERO GEAR BAG DUMP (IN MEMORY)
                # ---------------------------------------------------------
                hg_wallet = {
                    "XP": int(calculated_xp_pool),
                    "Forgehammer": int(inv_hammers),
                    "Mithril": int(inv_mithril),
                    "Mythic Piece": int(inv_mythic_pieces)
                }
                max_hg_budget = {k: max(1, v) for k, v in hg_wallet.items()}

                def _hg_eff(gain_val, cost_d, is_red=False):
                    used_pct = 0.0
                    for item_k, amt in cost_d.items():
                        if amt <= 0:
                            continue
                        pct = amt / max_hg_budget[item_k]
                        if item_k in ["Forgehammer", "Mithril", "Mythic Piece"] or (item_k == "XP" and is_red):
                            pct *= 10.0
                        used_pct += pct
                    return gain_val / max(0.0001, used_pct * 100.0)

                for _ in range(3000):
                    cands = []
                    for r_i, troop in enumerate(troop_list):
                        for slot in ["Helm", "Gloves", "Chest", "Boots"]:
                            cur_p = active_hg[troop][slot]
                            c_lvl, c_tier, c_mast = cur_p["lvl"], cur_p["tier"], cur_p["mastery"]
                            s_col = 2 if slot in ["Helm", "Boots"] else 3
                            cur_val = _piece_eff_stat(c_tier, c_lvl, c_mast)

                            if c_lvl in ascension_table:
                                if not (skip_conquest_gates and c_lvl in (139, 179)):
                                    req_m, req_mith, req_p = ascension_table[c_lvl]
                                    if c_mast >= req_m and hg_wallet["Mithril"] >= req_mith and hg_wallet["Mythic Piece"] >= req_p:
                                        nxt_t = "Red" if (c_lvl == 100 and c_tier == "Mythic") else c_tier
                                        b_delta = max(0.01, _piece_eff_stat(nxt_t, c_lvl + 1, c_mast) - cur_val)
                                        ca, cd = _imbuement_exp_bonuses(c_tier, c_lvl, slot)
                                        na, nd = _imbuement_exp_bonuses(nxt_t, c_lvl + 1, slot)
                                        c_gain = (b_delta * grads[r_i, s_col]) + ((na - ca) * grads[r_i, 0]) + ((nd - cd) * grads[r_i, 1])
                                        costs = {"Mithril": req_mith, "Mythic Piece": req_p}
                                        cands.append({"type": "asc", "troop": troop, "slot": slot, "nxt_t": nxt_t, "cost": costs, "eff": _hg_eff(c_gain, costs, True)})
                            else:
                                req_xp = calculate_hero_gear_xp_cost(c_lvl)
                                if req_xp > 0 and hg_wallet["XP"] >= req_xp and c_lvl < 200:
                                    s_delta = max(0.001, _piece_eff_stat(c_tier, c_lvl + 1, c_mast) - cur_val)
                                    costs = {"XP": req_xp}
                                    cands.append({"type": "lvl", "troop": troop, "slot": slot, "nxt_t": c_tier, "cost": costs, "eff": _hg_eff(s_delta * grads[r_i, s_col], costs, c_lvl >= 100)})

                            if c_tier != "Epic" and c_lvl >= 20 and c_mast < 20:
                                req_h = (c_mast + 1) * 10
                                req_p = max(0, c_mast - 9)
                                if hg_wallet["Forgehammer"] >= req_h and hg_wallet["Mythic Piece"] >= req_p:
                                    s_delta = max(0.01, _piece_eff_stat(c_tier, c_lvl, c_mast + 1) - cur_val)
                                    costs = {"Forgehammer": req_h, "Mythic Piece": req_p}
                                    cands.append({"type": "mast", "troop": troop, "slot": slot, "nxt_t": c_tier, "cost": costs, "eff": _hg_eff(s_delta * grads[r_i, s_col], costs)})

                    if not cands:
                        break
                    cands.sort(key=lambda x: x["eff"], reverse=True)
                    w = cands[0]
                    for ck, cv in w["cost"].items():
                        hg_wallet[ck] -= cv
                    if w["type"] in ("lvl", "asc"):
                        active_hg[w["troop"]][w["slot"]]["lvl"] += 1
                        active_hg[w["troop"]][w["slot"]]["tier"] = w["nxt_t"]
                    else:
                        active_hg[w["troop"]][w["slot"]]["mastery"] += 1

                for r_i, troop in enumerate(troop_list):
                    o_leth = _piece_eff_stat(**orig_hg[troop]["Helm"]) + _piece_eff_stat(**orig_hg[troop]["Boots"])
                    n_leth = _piece_eff_stat(**active_hg[troop]["Helm"]) + _piece_eff_stat(**active_hg[troop]["Boots"])
                    active_mat[r_i, 2] += (n_leth - o_leth)

                    o_hp = _piece_eff_stat(**orig_hg[troop]["Gloves"]) + _piece_eff_stat(**orig_hg[troop]["Chest"])
                    n_hp = _piece_eff_stat(**active_hg[troop]["Gloves"]) + _piece_eff_stat(**active_hg[troop]["Chest"])
                    active_mat[r_i, 3] += (n_hp - o_hp)

                    for slot in ["Helm", "Gloves", "Chest", "Boots"]:
                        oa, od = _imbuement_exp_bonuses(orig_hg[troop][slot]["tier"], orig_hg[troop][slot]["lvl"], slot)
                        na, nd = _imbuement_exp_bonuses(active_hg[troop][slot]["tier"], active_hg[troop][slot]["lvl"], slot)
                        active_mat[r_i, 0] += (na - oa)
                        active_mat[r_i, 1] += (nd - od)

                # ---------------------------------------------------------
                # 2. SIMULATE CHARMS BAG DUMP (IN MEMORY)
                # ---------------------------------------------------------
                ch_wallet = {"Guides": int(inv_guides), "Designs": int(inv_designs)}
                for _ in range(1000):
                    cands = []
                    w_g = 1.0 / (max(1, ch_wallet["Guides"]) ** 2)
                    w_d = 1.0 / (max(1, ch_wallet["Designs"]) ** 2)
                    for r_i, troop in enumerate(troop_list):
                        ch_sens = grads[r_i, 2] + grads[r_i, 3]
                        for s_idx, c_lvl in enumerate(active_charms[troop]):
                            if c_lvl >= max_charm_idx:
                                continue
                            t_lvl = c_lvl + 1
                            rg, rd = charm_atlas["guides"][t_lvl], charm_atlas["designs"][t_lvl]
                            if ch_wallet["Guides"] >= rg and ch_wallet["Designs"] >= rd and (rg > 0 or rd > 0):
                                sd = max(0.001, charm_atlas["deltas"][t_lvl])
                                eff = (sd * ch_sens) / max(1e-12, (rg * w_g) + (rd * w_d))
                                cands.append({"troop": troop, "slot": s_idx, "nxt": t_lvl, "g": rg, "d": rd, "eff": eff})
                    if not cands:
                        break
                    cands.sort(key=lambda x: x["eff"], reverse=True)
                    w = cands[0]
                    ch_wallet["Guides"] -= w["g"]
                    ch_wallet["Designs"] -= w["d"]
                    active_charms[w["troop"]][w["slot"]] = w["nxt"]

                for r_i, troop in enumerate(troop_list):
                    old_c = sum(sum(charm_atlas["deltas"][:lvl + 1]) for lvl in orig_charms[troop])
                    new_c = sum(sum(charm_atlas["deltas"][:lvl + 1]) for lvl in active_charms[troop])
                    active_mat[r_i, 2] += (new_c - old_c)
                    active_mat[r_i, 3] += (new_c - old_c)

                # ---------------------------------------------------------
                # 3. SIMULATE GOVERNOR GEAR BAG DUMP (IN MEMORY)
                # ---------------------------------------------------------
                gv_wallet = {"Satin": int(inv_satin), "Threads": int(inv_threads), "Vision": int(inv_vision)}
                max_gv_idx = len(gov_names) - 1
                tot_def_g = float(np.sum(grads[:, 1]))
                tot_atk_g = float(np.sum(grads[:, 0]))

                def _gov_sets(g_state):
                    all6 = list(g_state["infantry"]) + list(g_state["cavalry"]) + list(g_state["archer"])
                    s_d = sorted(all6, reverse=True)
                    return s_d[2], s_d[5], all6

                for _ in range(1000):
                    cands = []
                    w_s = 1.0 / (max(1, gv_wallet["Satin"]) ** 2)
                    w_t = 1.0 / (max(1, gv_wallet["Threads"]) ** 2)
                    w_v = 1.0 / (max(1, gv_wallet["Vision"]) ** 2)
                    c3_i, c6_i, all6_c = _gov_sets(active_gov)

                    for r_i, troop in enumerate(troop_list):
                        gv_sens = grads[r_i, 0] + grads[r_i, 1]
                        for p_idx, c_lvl in enumerate(active_gov[troop]):
                            if c_lvl >= max_gv_idx:
                                continue
                            t_lvl = c_lvl + 1
                            rs, rt, rv = gov_atlas["satin"][t_lvl], gov_atlas["threads"][t_lvl], gov_atlas["vision"][t_lvl]
                            if gv_wallet["Satin"] >= rs and gv_wallet["Threads"] >= rt and gv_wallet["Vision"] >= rv and (rs + rt + rv > 0):
                                b_delta = max(0.001, gov_atlas["deltas"][t_lvl])
                                set_gain = 0.0
                                if c_lvl == c6_i:
                                    j6 = max(0.0, gov_atlas["set_bonuses"][t_lvl] - gov_atlas["set_bonuses"][c6_i])
                                    set_gain += (j6 / float(max(1, sum(1 for x in all6_c if x == c6_i)))) * tot_atk_g
                                if c_lvl == c3_i:
                                    j3 = max(0.0, gov_atlas["set_bonuses"][t_lvl] - gov_atlas["set_bonuses"][c3_i])
                                    set_gain += (j3 / float(max(1, 3 - sum(1 for x in all6_c if x >= t_lvl)))) * tot_def_g
                                eff = ((b_delta * gv_sens) + set_gain) / max(1e-12, (rs * w_s) + (rt * w_t) + (rv * w_v))
                                cands.append({"troop": troop, "slot": p_idx, "nxt": t_lvl, "s": rs, "t": rt, "v": rv, "eff": eff})
                    if not cands:
                        break
                    cands.sort(key=lambda x: x["eff"], reverse=True)
                    w = cands[0]
                    gv_wallet["Satin"] -= w["s"]
                    gv_wallet["Threads"] -= w["t"]
                    gv_wallet["Vision"] -= w["v"]
                    active_gov[w["troop"]][w["slot"]] = w["nxt"]

                o3, o6, _ = _gov_sets(orig_gov)
                n3, n6, _ = _gov_sets(active_gov)
                d_3pc_def = gov_atlas["set_bonuses"][n3] - gov_atlas["set_bonuses"][o3]
                d_6pc_atk = gov_atlas["set_bonuses"][n6] - gov_atlas["set_bonuses"][o6]
                for r_i, troop in enumerate(troop_list):
                    o_gv = sum(gov_atlas["deltas"][:orig_gov[troop][0] + 1]) + sum(gov_atlas["deltas"][:orig_gov[troop][1] + 1])
                    n_gv = sum(gov_atlas["deltas"][:active_gov[troop][0] + 1]) + sum(gov_atlas["deltas"][:active_gov[troop][1] + 1])
                    active_mat[r_i, 0] += (n_gv - o_gv) + d_6pc_atk
                    active_mat[r_i, 1] += (n_gv - o_gv) + d_3pc_def

                # ---------------------------------------------------------
                # 4. RE-MEASURE POST-DUMP GAUNTLET GRADIENTS
                # ---------------------------------------------------------
                p_msg.markdown("**🔄 Re-measuring Post-Dump Gauntlet Gradients...**")
                grads, after_win, after_my, after_opp, after_sc_list, per_sc_grads = _measure_gauntlet_grads(
                    active_mat, int(prio_mc_runs), p_bar, 0.50, 0.45
                )

                up_rows = []
                for troop in troop_list:
                    for slot in ["Helm", "Gloves", "Chest", "Boots"]:
                        o_p, n_p = orig_hg[troop][slot], active_hg[troop][slot]
                        if o_p != n_p:
                            up_rows.append({
                                "System": "🛡️ Hero Gear",
                                "Piece": f"{troop.capitalize()} {slot}",
                                "Projected Change": f"{o_p['tier']} Lv{o_p['lvl']} M{o_p['mastery']} ➔ {n_p['tier']} Lv{n_p['lvl']} M{n_p['mastery']}"
                            })
                    for s_idx in range(6):
                        if orig_charms[troop][s_idx] != active_charms[troop][s_idx]:
                            up_rows.append({
                                "System": "⚡ Charms",
                                "Piece": f"{troop.capitalize()} Slot #{s_idx + 1}",
                                "Projected Change": f"{charm_names[orig_charms[troop][s_idx]]} ➔ {charm_names[active_charms[troop][s_idx]]}"
                            })
                    for p_idx in range(2):
                        if orig_gov[troop][p_idx] != active_gov[troop][p_idx]:
                            up_rows.append({
                                "System": "👑 Gov Gear",
                                "Piece": f"{troop.capitalize()} Piece #{p_idx + 1}",
                                "Projected Change": f"{gov_names[orig_gov[troop][p_idx]]} ➔ {gov_names[active_gov[troop][p_idx]]}"
                            })

                short_map = {"infantry": "inf", "cavalry": "cav", "archer": "arc"}
                proj_inv = {
                    "hero_gear_slots": {
                        f"g_{short_map[t]}_{s.lower()}": {
                            "t": active_hg[t][s]["tier"],
                            "l": int(active_hg[t][s]["lvl"]),
                            "m": int(active_hg[t][s]["mastery"])
                        }
                        for t in troop_list for s in ["Helm", "Gloves", "Chest", "Boots"]
                    },
                    "hero_gear_materials": {
                        "g_xp_green": int(hg_wallet["XP"] // 10),
                        "g_xp_purple": 0, "g_xp_com": 0, "g_xp_uncom": 0, "g_xp_rare": 0, "g_xp_epic": 0,
                        "g_inv_hammers": int(hg_wallet["Forgehammer"]),
                        "g_inv_mithril": int(hg_wallet["Mithril"]),
                        "g_inv_pieces": int(hg_wallet["Mythic Piece"]),
                    },
                    "charms_slots": {
                        "inf": [int(x) for x in active_charms["infantry"]],
                        "cav": [int(x) for x in active_charms["cavalry"]],
                        "arc": [int(x) for x in active_charms["archer"]],
                    },
                    "charms_materials": {
                        "ch_inv_guides": int(ch_wallet["Guides"]),
                        "ch_inv_designs": int(ch_wallet["Designs"]),
                    },
                    "gov_gear_slots": {
                        "inf": [int(x) for x in active_gov["infantry"]],
                        "cav": [int(x) for x in active_gov["cavalry"]],
                        "arc": [int(x) for x in active_gov["archer"]],
                    },
                    "gov_gear_materials": {
                        "gv_inv_satin": int(gv_wallet["Satin"]),
                        "gv_inv_threads": int(gv_wallet["Threads"]),
                        "gv_inv_vision": int(gv_wallet["Vision"]),
                    }
                }

                sc_compare_rows = []
                for b_m, a_m in zip(before_sc_list, after_sc_list):
                    sc_compare_rows.append({
                        "Scenario": b_m["Scenario"],
                        "Weight": b_m["Weight"],
                        "Before Win %": f"{b_m['win']:.1f}%",
                        "After Win %": f"{a_m['win']:.1f}% ({a_m['win'] - b_m['win']:+.1f}%)",
                        "Your Survivors": f"{a_m['my_surv']:,.0f} ({a_m['my_surv'] - b_m['my_surv']:+,.0f})",
                    })
                hg_kvk_dump = ((int(inv_hammers) - hg_wallet["Forgehammer"]) * 4000) + ((int(inv_mithril) - hg_wallet["Mithril"]) * 40000)
                ch_score_dump = sum(
                    sum(charm_atlas["scores"][orig_charms[t][i] + 1 : active_charms[t][i] + 1])
                    for t in troop_list for i in range(6)
                )
                gv_score_dump = sum(
                    sum(gov_atlas["score_deltas"][orig_gov[t][i] + 1 : active_gov[t][i] + 1])
                    for t in troop_list for i in range(2)
                )
                kvk_dump = {
                    "hero_gear": hg_kvk_dump,
                    "charms": ch_score_dump * 70,
                    "gov_gear": gv_score_dump * 36,
                    "total": hg_kvk_dump + (ch_score_dump * 70) + (gv_score_dump * 36),
                }
                dump_summary = {
                    "before_win": before_win, "after_win": after_win,
                    "before_my": before_my, "after_my": after_my,
                    "before_opp": before_opp, "after_opp": after_opp,
                    "sc_compare": sc_compare_rows,
                    "stat_deltas": active_mat - orig_mat,
                    "upgrades": up_rows,
                    "rem_hg": hg_wallet, "rem_ch": ch_wallet, "rem_gv": gv_wallet,
                    "kvk_dump": kvk_dump,
                    "proj_json": json.dumps(proj_inv, indent=4)
                    
                }

            # =============================================================
            # PRIORITY RANKER (RUNS ON BLENDED GAUNTLET GRADIENTS)
            # =============================================================
            COST_WEIGHT = {
                "satin": 2.0, "thread": 200.0, "vision": 1000.0,
                "guide": 1000.0, "design": 1000.0,
                "hammer": 2500.0, "mithril": 10000.0, "mythic_piece": 250000.0
            }

            priorities = []

            # --- A. HERO GEAR (Mastery & Ascension per Piece) ---
            for r_i, troop in enumerate(troop_list):
                for slot, col_i, stat_lbl in [("Helm", 2, "Lethality"), ("Boots", 2, "Lethality"), ("Gloves", 3, "Health"), ("Chest", 3, "Health")]:
                    p = active_hg[troop][slot]
                    cur_stat = _piece_eff_stat(p["tier"], p["lvl"], p["mastery"])

                    if p["tier"] != "Epic" and p["lvl"] >= 20 and p["mastery"] < 20:
                        nxt_stat = _piece_eff_stat(p["tier"], p["lvl"], p["mastery"] + 1)
                        req_h = (p["mastery"] + 1) * 10
                        req_p = max(0, p["mastery"] - 9)
                        cost = (req_h * COST_WEIGHT["hammer"]) + (req_p * COST_WEIGHT["mythic_piece"])
                        gain = (nxt_stat - cur_stat) * grads[r_i, col_i]
                        buy_str = "Forgehammers" + (" + Mythic Gear" if req_p > 0 else "")
                        priorities.append({
                            "Category": "🛡️ Hero Gear",
                            "Target": f"{troop.capitalize()} {slot} ({stat_lbl})",
                            "Next Step": f"Mastery {p['mastery']} ➔ {p['mastery'] + 1}",
                            "Buy in Stores": buy_str,
                            "Raw ROI": gain / max(1.0, cost)
                        })

                    if p["lvl"] in ascension_table:
                        req_m_lvl, req_mith, req_p = ascension_table[p["lvl"]]
                        nxt_t = "Red" if (p["lvl"] == 100 and p["tier"] == "Mythic") else p["tier"]
                        nxt_stat = _piece_eff_stat(nxt_t, p["lvl"] + 1, p["mastery"])
                        ca, cd = _imbuement_exp_bonuses(p["tier"], p["lvl"], slot)
                        na, nd = _imbuement_exp_bonuses(nxt_t, p["lvl"] + 1, slot)
                        cost = (req_mith * COST_WEIGHT["mithril"]) + (req_p * COST_WEIGHT["mythic_piece"])
                        gain = (max(0.01, nxt_stat - cur_stat) * grads[r_i, col_i]) + ((na - ca) * grads[r_i, 0]) + ((nd - cd) * grads[r_i, 1])
                        buy_parts = []
                        if req_mith > 0: buy_parts.append("Mithril")
                        if req_p > 0: buy_parts.append("Mythic Gear")
                        priorities.append({
                            "Category": "🛡️ Hero Gear",
                            "Target": f"{troop.capitalize()} {slot} (Ascend)",
                            "Next Step": f"Lv {p['lvl']} ➔ {p['lvl'] + 1} ({nxt_t})",
                            "Buy in Stores": " + ".join(buy_parts) if buy_parts else "Gear XP",
                            "Raw ROI": gain / max(1.0, cost)
                        })

            # --- B. CHARMS (Best Next Slot per Troop Class) ---
            for r_i, troop in enumerate(troop_list):
                best_ch = None
                for s_idx, lvl in enumerate(active_charms[troop]):
                    if lvl >= max_charm_idx:
                        continue
                    nxt = lvl + 1
                    req_g = charm_atlas["guides"][nxt]
                    req_d = charm_atlas["designs"][nxt]
                    cost = (req_g * COST_WEIGHT["guide"]) + (req_d * COST_WEIGHT["design"])
                    gain = charm_atlas["deltas"][nxt] * (grads[r_i, 2] + grads[r_i, 3])
                    roi = gain / max(1.0, cost)
                    if best_ch is None or roi > best_ch["Raw ROI"]:
                        best_ch = {
                            "Category": "⚡ Charms",
                            "Target": f"{troop.capitalize()} Charms (Slot #{s_idx + 1})",
                            "Next Step": f"{charm_names[lvl]} ➔ {charm_names[nxt]}",
                            "Buy in Stores": "Charm Guides & Designs",
                            "Raw ROI": roi
                        }
                if best_ch:
                    priorities.append(best_ch)

            # --- C. GOVERNOR GEAR (Best Next Piece per Troop Class, incl. 3pc/6pc Set Lookahead) ---
            all_6_gv = list(active_gov["infantry"]) + list(active_gov["cavalry"]) + list(active_gov["archer"])
            s_desc = sorted(all_6_gv, reverse=True)
            c3, c6 = s_desc[2], s_desc[5]
            total_army_def_grad = float(np.sum(grads[:, 1]))
            total_army_atk_grad = float(np.sum(grads[:, 0]))

            for r_i, troop in enumerate(troop_list):
                best_gv = None
                for p_idx, lvl in enumerate(active_gov[troop]):
                    if lvl >= len(gov_names) - 1:
                        continue
                    nxt = lvl + 1
                    req_s, req_t, req_v = gov_atlas["satin"][nxt], gov_atlas["threads"][nxt], gov_atlas["vision"][nxt]
                    cost = (req_s * COST_WEIGHT["satin"]) + (req_t * COST_WEIGHT["thread"]) + (req_v * COST_WEIGHT["vision"])

                    set_gain = 0.0
                    if lvl == c6:
                        jump = max(0.0, gov_atlas["set_bonuses"][nxt] - gov_atlas["set_bonuses"][c6])
                        set_gain += (jump / float(max(1, sum(1 for x in all_6_gv if x == c6)))) * total_army_atk_grad
                    if lvl == c3:
                        jump = max(0.0, gov_atlas["set_bonuses"][nxt] - gov_atlas["set_bonuses"][c3])
                        set_gain += (jump / float(max(1, 3 - sum(1 for x in all_6_gv if x >= nxt)))) * total_army_def_grad

                    gain = (gov_atlas["deltas"][nxt] * float(np.sum(grads[r_i, 0:2]))) + set_gain
                    roi = gain / max(1.0, cost)

                    buy_parts = ["Satin", "Gilded Threads"]
                    if req_v > 0:
                        buy_parts.append("Artisan's Vision")

                    if best_gv is None or roi > best_gv["Raw ROI"]:
                        best_gv = {
                            "Category": "👑 Governor Gear",
                            "Target": f"{troop.capitalize()} Gov Gear (Piece #{p_idx + 1})",
                            "Next Step": f"{gov_names[lvl]} ➔ {gov_names[nxt]}",
                            "Buy in Stores": ", ".join(buy_parts),
                            "Raw ROI": roi
                        }
                if best_gv:
                    priorities.append(best_gv)

            priorities.sort(key=lambda x: x["Raw ROI"], reverse=True)
            max_roi = max((p["Raw ROI"] for p in priorities), default=1.0)
            for rank_i, p in enumerate(priorities, 1):
                p["Rank"] = rank_i
                p["Priority Score"] = round((p["Raw ROI"] / max(1e-9, max_roi)) * 100.0, 1)

            p_bar.empty()
            p_msg.empty()

            st.session_state["simple_prio_results"] = priorities
            st.session_state["simple_prio_grads"] = grads
            st.session_state["simple_prio_per_sc_grads"] = per_sc_grads
            st.session_state["simple_prio_base_sc"] = before_sc_list
            st.session_state["simple_prio_dump_summary"] = dump_summary

        # --- DISPLAY RESULTS ---
        if "simple_prio_results" in st.session_state and st.session_state["simple_prio_results"]:
            res = st.session_state["simple_prio_results"]
            ds = st.session_state.get("simple_prio_dump_summary")

            if ds is not None:
                st.success(f"🎒 **Post-Bag-Dump Projection Active** — Simulated **{len(ds['upgrades'])}** piece upgrades across Tabs 3–5 (your real equipped gear is untouched).")
                dm1, dm2, dm3, dm4 = st.columns(4)
                dm1.metric("Before Weighted Win %", f"{ds['before_win']:.1f}%")
                dm2.metric("After Weighted Win %", f"{ds['after_win']:.1f}%", f"{ds['after_win'] - ds['before_win']:+.1f}% Win Chance")
                dm3.metric("Your Weighted Survivors", f"{ds['after_my']:,.0f}", f"{ds['after_my'] - ds['before_my']:+,.0f} Troops")
                dm4.metric("Rival Weighted Survivors", f"{ds['after_opp']:,.0f}", f"{ds['after_opp'] - ds['before_opp']:+,.0f} Enemy Troops", delta_color="inverse")
                if "kvk_dump" in ds:
                    kd = ds["kvk_dump"]
                    st.markdown("#### 🏆 Projected Combined KvK Prep Points (Full Bag Dump)")
                    kd1, kd2, kd3, kd4 = st.columns(4)
                    kd1.metric("Combined KvK Points", f"{kd['total']:,.0f}")
                    kd2.metric("Charms (Days 1 / 3 / 4)", f"{kd['charms']:,.0f}")
                    kd3.metric("Hero Gear (Days 4 / 5)", f"{kd['hero_gear']:,.0f}")
                    kd4.metric("Gov Gear (Day 5 Only)", f"{kd['gov_gear']:,.0f}")


                if len(ds["sc_compare"]) > 1:
                    st.markdown("#### ⚔️ Gauntlet Scenario Impact (Before ➔ After Bag Dump)")
                    st.dataframe(pd.DataFrame(ds["sc_compare"]), hide_index=True, use_container_width=True)

                with st.expander("📦 Simulated Bag Dump Breakdown (Upgrades, Stat Deltas & Stranded Reserves)", expanded=False):
                    st.markdown("**Net Combat Stat Gains Added to Your 12 Stats**")
                    d_df = pd.DataFrame(
                        ds["stat_deltas"],
                        index=["Infantry", "Cavalry", "Archers"],
                        columns=["Attack %", "Defense %", "Lethality %", "Health %"]
                    )
                    st.dataframe(d_df.style.format("{:+.2f}%"), use_container_width=True)

                    if ds["upgrades"]:
                        st.markdown("**Projected Upgrades Applied**")
                        st.dataframe(pd.DataFrame(ds["upgrades"]), hide_index=True, use_container_width=True)

                    st.markdown("**Remaining Reserves After Dump**")
                    rc1, rc2, rc3 = st.columns(3)
                    rc1.caption(f"**Hero Gear:** {ds['rem_hg']['XP']:,} XP | {ds['rem_hg']['Forgehammer']:,} Hammers | {ds['rem_hg']['Mithril']:,} Mithril | {ds['rem_hg']['Mythic Piece']:,} Pieces")
                    rc2.caption(f"**Charms:** {ds['rem_ch']['Guides']:,} Guides | {ds['rem_ch']['Designs']:,} Designs")
                    rc3.caption(f"**Gov Gear:** {ds['rem_gv']['Satin']:,} Satin | {ds['rem_gv']['Threads']:,} Threads | {ds['rem_gv']['Vision']:,} Vision")

                    st.download_button(
                        label="⬇️ Download Projected Post-Dump Inventory (.json)",
                        data=ds["proj_json"],
                        file_name="projected_post_kvk_dump.json",
                        mime="application/json",
                        use_container_width=True
                    )
            elif "simple_prio_base_sc" in st.session_state and len(st.session_state["simple_prio_base_sc"]) > 1:
                st.markdown("#### ⚔️ Active Gauntlet Baseline")
                base_rows = [{
                    "Scenario": m["Scenario"],
                    "Weight": m["Weight"],
                    "Win %": f"{m['win']:.1f}%",
                    "Your Avg Survivors": f"{m['my_surv']:,.0f}",
                    "Rival Avg Survivors": f"{m['opp_surv']:,.0f}",
                } for m in st.session_state["simple_prio_base_sc"]]
                st.dataframe(pd.DataFrame(base_rows), hide_index=True, use_container_width=True)

            st.markdown("### 🏆 Top 3 Priorities" + (" (After Bag Dump)" if ds is not None else " Right Now"))
            top_cols = st.columns(3)
            for idx_t, item in enumerate(res[:3]):
                with top_cols[idx_t]:
                    with st.container(border=True):
                        st.markdown(f"**#{idx_t + 1} — {item['Category']}**")
                        st.markdown(f"#### {item['Target']}")
                        st.caption(f"Next: {item['Next Step']}")
                        st.success(f"🛒 **Buy:** {item['Buy in Stores']}")

            st.markdown("### 📋 Full Upgrade Priority List")
            df_prio = pd.DataFrame(res)[["Rank", "Category", "Target", "Next Step", "Buy in Stores", "Priority Score"]]
            st.dataframe(
                df_prio,
                column_config={
                    "Priority Score": st.column_config.ProgressColumn(
                        "Priority Score", format="%.1f", min_value=0.0, max_value=100.0
                    )
                },
                hide_index=True,
                use_container_width=True
            )

            with st.expander("📊 Breakdown: Which Stats Your Army Needs Most (Normalized, Mean = 100)", expanded=False):
                st.markdown("**Blended Gauntlet Stat Weights**")
                g_df = pd.DataFrame(
                    st.session_state["simple_prio_grads"],
                    index=["Infantry", "Cavalry", "Archers"],
                    columns=["Attack", "Defense", "Lethality", "Health"]
                )
                st.dataframe(g_df.style.format("{:,.1f}"), use_container_width=True)

                per_sc = st.session_state.get("simple_prio_per_sc_grads", {})
                if len(per_sc) > 1:
                    st.markdown("**Individual Scenario Gradients**")
                    sc_tabs = st.tabs(list(per_sc.keys()))
                    for sc_tab, (sc_name, sc_mat) in zip(sc_tabs, per_sc.items()):
                        with sc_tab:
                            st.dataframe(
                                pd.DataFrame(
                                    sc_mat,
                                    index=["Infantry", "Cavalry", "Archers"],
                                    columns=["Attack", "Defense", "Lethality", "Health"]
                                ).style.format("{:,.1f}"),
                                use_container_width=True
                            )

        else:
            st.info("Sync your matchup from **Tab 1 (Battle Sim)**, check your gear levels in Tabs 3–5, then click **Find My Top Purchase Priorities**.")
    # =========================================================================
    # --- TAB 6: USER MANUAL ---
    # =========================================================================
    with tab_manual:
        st.header("📖 User Manual")
        st.caption("Centralized operating guide for combat simulation, OCR parsing, and mathematical gear optimization.")
        st.markdown("""
        ### 👑 FRANK-Optimizer: Master Suite
        * **Unified Battle Sim & Optimizer (Tab 1):** Run a baseline multi-rally simulation, or choose an optimization target at the top to run the baseline first and display the optimal troop ratio / joiner configuration directly underneath.
        * **1-Click Upgrade Sync:** Use the sync buttons in Tab 1 to push your exact Wave 1 + Garrison setup (including Tier, TG, Widgets, Joiners, and Stats) straight into the Hero Gear, Charms, and Governor Gear tabs.
        * **Master Upgrade Inventory (Sidebar):** Download and re-upload a single `.json` file containing all 12 Hero Gear slots, 18 Charm slots, 6 Governor Gear slots, and all stockpiled upgrade materials.
        """)