import numpy as np
import pandas as pd
import copy
import math

# Load the base stats database globally
try:
    TROOP_DB = pd.read_csv('troop_stats.csv')
except FileNotFoundError:
    TROOP_DB = None

def get_base_stats(troop_type, tier, tg_level):
    """Fetches [Attack, Defense, Lethality, Health] from troop_stats.csv or exact TG0-TG8 table."""
    vec = None
    if TROOP_DB is not None:
        try:
            row = TROOP_DB[(TROOP_DB['Type'] == troop_type) & 
                           (TROOP_DB['Tier'] == tier) & 
                           (TROOP_DB['TG'] == tg_level)]
            if not row.empty:
                vec = row[['Attack', 'Defense', 'Lethality', 'Health']].values[0].astype(float)
        except Exception:
            pass

    if vec is None:
        t10_base = {'infantry': [12.0, 15.0, 10.0, 15.0], 'cavalry': [14.0, 11.0, 14.0, 11.0], 'archers': [16.0, 10.0, 16.0, 10.0]}
        base_vec = np.array(t10_base.get(troop_type, t10_base['infantry']), dtype=float)
        vec = base_vec * (1.15 ** (int(tier) - 10)) * (1.0 + 0.05 * int(tg_level))


    # Apply TG8 passive base stat bonuses directly from skill descriptions
    if tg_level >= 8:
        if troop_type == 'infantry':
            vec[1] *= 1.04  # Immortalists: +4% basic Infantry Defense
        elif troop_type == 'archers':
            vec[0] *= 1.04  # Truegold Wind: +4% basic Archer Attack

    return vec

STAR_TIER_FRACTIONS = [0.0, 0.14, 0.28, 0.46, 0.69, 1.00]
STAR_SKILL_SCALE = {0: 0.20, 1: 0.40, 2: 0.60, 3: 0.80, 4: 1.00, 5: 1.00}


def get_star_fraction(stars, sub_tier=0):
    """Maps (stars 0..5, sub_tier 0..5) to fraction of 5★ Expedition Atk/Def %."""
    s = max(0, min(5, int(stars)))
    sub = max(0, min(5, int(sub_tier)))
    if s >= 5:
        return 1.0
    return STAR_TIER_FRACTIONS[s] + (STAR_TIER_FRACTIONS[s + 1] - STAR_TIER_FRACTIONS[s]) * (sub / 6.0)

def get_active_widget_skill_val(widget_lvl, max_val=0.15):
    """Scales active Rally/Garrison widget skill by even widget levels (0..10)."""
    lvl = max(0, min(10, int(widget_lvl)))
    scale_map = {
        0: 0.0, 1: 0.0,
        2: 5.0 / 15.0, 3: 5.0 / 15.0,
        4: 7.5 / 15.0, 5: 7.5 / 15.0,
        6: 10.0 / 15.0, 7: 10.0 / 15.0,
        8: 12.5 / 15.0, 9: 12.5 / 15.0,
        10: 1.0
    }
    return float(max_val) * scale_map[lvl]

def get_hero_card_bonuses(hero_name, stars=5, sub_tier=0, widget_lvl=0, hero_db=None):
    """Returns (troop_class_idx, exp_atk_def_pct, widget_hp_leth_pct) for a hero."""
    if not hero_name or hero_name == "None":
        return None, 0.0, 0.0
    db = hero_db if hero_db is not None else load_hero_db()
    h = db.get(hero_name)
    if not h:
        return None, 0.0, 0.0
    t_cls = h.get("troop_class")
    exp_pct = h.get("max_exp_pct", 0.0) * get_star_fraction(stars, sub_tier)
    w_lvl = max(0, min(10, int(widget_lvl)))
    wid_pct = (h.get("max_widget_pct", 0.0) * (w_lvl / 10.0)) if h.get("widget", {}).get("has_widget", False) else 0.0
    return t_cls, exp_pct, wid_pct

def swap_lead_heroes_stats(
    base_stats_mat, base_leads, base_stars, base_widgets,
    new_leads, new_stars, new_widgets, hero_db=None, stats_include_baseline=True, base_scenario=None
):
    """
    Adjusts a 3x4 stat matrix ([Atk, Def, Leth, HP] x [Inf, Cav, Arc]) when swapping lead heroes.
    If stats_include_baseline=True and base_scenario ('rally'/'garrison') is provided,
    strips the baseline active widget multiplier before subtracting card/passive stats.
    """
    db = hero_db if hero_db is not None else load_hero_db()
    mat = np.array(base_stats_mat, dtype=float).copy()

    def _unpack_star(val):
        if isinstance(val, (tuple, list)):
            return int(val[0]), int(val[1]) if len(val) > 1 else 0
        return int(val), 0

    if stats_include_baseline:
        # 1. Strip baseline active Rally/Garrison widget multiplier if baked into the report
        if base_scenario:
            base_w_buckets = np.zeros(4)
            for i, h_name in enumerate(base_leads[:3]):
                if h_name in db:
                    w = db[h_name].get('widget', {})
                    w_lvl = base_widgets[i] if i < len(base_widgets) else 0
                    if w.get('has_widget') and w.get('scenario') == base_scenario and w_lvl > 0:
                        wt = w['type']
                        wv = get_active_widget_skill_val(w_lvl, w.get('val', 0.15))
                        if wt == 'atk': base_w_buckets[0] += wv
                        elif wt in ['def', 'defense']: base_w_buckets[1] += wv
                        elif wt in ['leth', 'lethality']: base_w_buckets[2] += wv
                        elif wt in ['hp', 'health']: base_w_buckets[3] += wv
            for col in range(4):
                if base_w_buckets[col] > 0:
                    mat[:, col] = (((1.0 + mat[:, col] / 100.0) / (1.0 + base_w_buckets[col])) - 1.0) * 100.0

        # 2. Subtract baseline hero card Exp Atk/Def % and passive Widget HP/Leth %
        for i, h_name in enumerate(base_leads[:3]):
            st_val, sub_val = _unpack_star(base_stars[i]) if i < len(base_stars) else (5, 0)
            w_val = base_widgets[i] if i < len(base_widgets) else 0
            t_cls, exp_pct, wid_pct = get_hero_card_bonuses(h_name, st_val, sub_val, w_val, db)
            if t_cls is not None:
                mat[t_cls, 0] -= exp_pct
                mat[t_cls, 1] -= exp_pct
                mat[t_cls, 2] -= wid_pct
                mat[t_cls, 3] -= wid_pct

    # 3. Add new hero card Exp Atk/Def % and passive Widget HP/Leth %
    for i, h_name in enumerate(new_leads[:3]):
        st_val, sub_val = _unpack_star(new_stars[i]) if i < len(new_stars) else (5, 0)
        w_val = new_widgets[i] if i < len(new_widgets) else 0
        t_cls, exp_pct, wid_pct = get_hero_card_bonuses(h_name, st_val, sub_val, w_val, db)
        if t_cls is not None:
            mat[t_cls, 0] += exp_pct
            mat[t_cls, 1] += exp_pct
            mat[t_cls, 2] += wid_pct
            mat[t_cls, 3] += wid_pct

    return np.maximum(0.0, mat)



class TroopSide:
    def __init__(self, troops, stats, leader_heroes, supporter_heroes, tier=10, tg_level=5, widget_levels=None, stats_include_widgets=False, leader_stars=None, stats_include_active_widgets=None):
        self.troops = np.array(troops, dtype=float)
        self.bonus_stats_percentage = np.array(stats, dtype=float)
        self.leader_heroes = leader_heroes
        self.supporter_heroes = supporter_heroes
        self.tier = tier
        self.tg_level = tg_level
        self.widget_levels = widget_levels if widget_levels else [0] * 7
        self.stats_include_widgets = stats_include_widgets
        self.stats_include_active_widgets = stats_include_widgets if stats_include_active_widgets is None else stats_include_active_widgets
        self.leader_stars = leader_stars if leader_stars is not None else [5, 5, 5]


        types = ['infantry', 'cavalry', 'archers']
        self.true_base_stats = np.zeros((3, 4))
        for i, t_type in enumerate(types):
            self.true_base_stats[i] = get_base_stats(t_type, self.tier, self.tg_level)

        ui_pct = np.copy(self.bonus_stats_percentage)
        if not self.stats_include_widgets:
            db = load_hero_db()
            for idx, h_name in enumerate(self.leader_heroes[:3]):
                s_val = self.leader_stars[idx] if (self.leader_stars and idx < len(self.leader_stars)) else 5
                st_i, sub_i = (int(s_val[0]), int(s_val[1])) if isinstance(s_val, (tuple, list)) else (int(s_val), 0)
                w_lvl = self.widget_levels[idx] if idx < len(self.widget_levels) else 0
                t_cls, exp_pct, wid_pct = get_hero_card_bonuses(h_name, st_i, sub_i, w_lvl, db)
                if t_cls is not None:
                    ui_pct[t_cls, 0] += exp_pct
                    ui_pct[t_cls, 1] += exp_pct
                    ui_pct[t_cls, 2] += wid_pct
                    ui_pct[t_cls, 3] += wid_pct


        self.ui_multipliers = 1.0 + (ui_pct / 100.0)

    @property
    def stats(self):
        return self.bonus_stats_percentage

    def clone(self):
        return copy.deepcopy(self)

# =========================================================================
# --- HERO DATABASE (WITH TROOP CLASS, 5★ EXP %, AND +10 WIDGET PASSIVE %) ---
# troop_class: 0 = Infantry, 1 = Cavalry, 2 = Archer
# =========================================================================
def load_hero_db():
    db = {}

    # --- GEN 1 ---
    db['Amadeus'] = {
        'troop_class': 0, 'max_exp_pct': 260.21, 'max_widget_pct': 62.50,
        'skill1': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25},
        'skill2': {'type': 'special_stat', 'stat': 'atk', 'val': 0.25},
        'skill3': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg', 'val': 0.50},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'atk', 'val': 0.15}
    }
    db['Helga'] = {
        'troop_class': 0, 'max_exp_pct': 200.16, 'max_widget_pct': 55.50,
        'skill1' : {'type': 'proc', 'chance': 0.40, 'effect': 'dmg_reduction', 'val': 0.5, 'unique_id': 'shared_dmg_reduct_50'},
        'skill2': {'type': 'special_stat', 'stat': 'atk', 'val': 0.25},
        'skill3': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'lethality', 'val': 0.15}
    }
    db['Saul'] = {
        'troop_class': 2, 'max_exp_pct': 200.16, 'max_widget_pct': 50.00,
        'skill1': [{'type': 'special_stat', 'stat': 'def', 'val': 0.10}, {'type': 'special_stat', 'stat': 'hp', 'val': 0.15}],
        'skill2': {'type': 'none'},
        'skill3': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'atk', 'val': 0.15}
    }
    db['Jabel'] = {
        'troop_class': 1, 'max_exp_pct': 200.16, 'max_widget_pct': 50.00,
        'skill1': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg_reduction', 'val': 0.50, 'unique_id': 'shared_dmg_reduct_50'},
        'skill2': {'type': 'proc', 'chance': 0.50, 'effect': 'dmg', 'val': 0.50},
        'skill3': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'lethality', 'val': 0.15}
    }

    # --- GEN 2 ---
    db['Zoe'] = {
        'troop_class': 0, 'max_exp_pct': 240.19, 'max_widget_pct': 60.0,
        'skill1': {'type': 'proc', 'chance': 0.20, 'effect': 'dmg', 'val': 0.40, 'duration': 3, 'unique_id': 'zoe_sunder'},
        'skill2': {'type': 'special_stat', 'stat': 'atk', 'val': 0.25},
        'skill3': {'type': 'proc', 'chance': 0.50, 'effect': 'enemy_taken_up', 'val': 0.50, 'per_troop_type': True, 'unique_id': 'shared_taken_up_50'},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'atk', 'val': 0.15}
    }
    db['Marlin'] = {
        'troop_class': 2, 'max_exp_pct': 240.19, 'max_widget_pct': 60.0,
        'skill1': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg', 'val': 0.50},
        'skill2': {'type': 'proc', 'chance': 0.20, 'effect': 'enemy_leth_down', 'val': 0.50, 'duration': 2, 'per_troop_type': True, 'unique_id': 'marlin_rumhead'},
        'skill3': {'type': 'proc', 'chance': 0.50, 'effect': 'dmg', 'val': 0.50},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'lethality', 'val': 0.15}
    }
    db['Hilde'] = {
        'troop_class': 1, 'max_exp_pct': 240.19, 'max_widget_pct': 60.00,
        'skill1': [{'type': 'special_stat', 'stat': 'atk', 'val': 0.15}, {'type': 'special_stat', 'stat': 'def', 'val': 0.10}],
        'skill2': {'type': 'proc', 'chance': 0.25, 'effect': 'dmg', 'val': 1.00},
        'skill3': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg_reduction', 'val': 0.50, 'unique_id': 'shared_dmg_reduct_50'},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'health', 'val': 0.15}
    }

    # --- GEN 3 ---
    db['Petra'] = {
        'troop_class': 1, 'max_exp_pct': 290.23, 'max_widget_pct': 71.50,
        'skill1': {'type': 'proc', 'chance': 0.50, 'effect': 'enemy_taken_up', 'val': 0.50, 'per_troop_type': True, 'unique_id': 'shared_taken_up_50'},
        'skill2': {'type': 'proc', 'chance': 0.50, 'effect': 'atk', 'val': 0.50},
        'skill3': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg_reduction', 'val': 0.50, 'unique_id': 'shared_dmg_reduct_50'},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'atk', 'val': 0.15}
    }
    
    db['Eric'] = {
        'troop_class': 0, 'max_exp_pct': 290.23, 'max_widget_pct': 71.50,
        'skill1': {'type': 'enemy_dmg_down', 'val': 0.20},
        'skill2': {'type': 'dmg_reduction', 'val': 0.20},
        'skill3': {'type': 'special_stat', 'stat': 'hp', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'defense', 'val': 0.15}
    }
    db['Jaegar'] = {
        'troop_class': 2, 'max_exp_pct': 290.23, 'max_widget_pct': 71.50,
        'skill1': {'type': 'proc', 'chance': 0.20, 'effect': 'dmg', 'val': 0.40, 'duration': 3, 'unique_id': 'jaeger_tempest'},
        'skill2': {'type': 'proc', 'chance': 0.20, 'effect': 'enemy_leth_down', 'val': 0.50, 'duration': 2, 'per_troop_type': True, 'unique_id': 'jaeger_resistance'},
        'skill3': {'type': 'special_stat', 'stat': 'hp', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'health', 'val': 0.15}
    }

    db['Alcar'] = {
        'troop_class': 0, 'max_exp_pct': 370.30, 'max_widget_pct': 92.50,
        'skill1': {'type': 'timed_shield', 'interval': 5, 'duration': 2, 'val': 0.70, 'targets': [0, 2], 'unique_id': 'alcar_shield'},
        'skill2': {'type': 'class_dmg_buff', 'buffs': [1.00, 0.10, 0.10]},
        'skill3': [
            {'type': 'class_dmg_buff', 'buffs': [0.60, 0.0, 0.0]},
            {'type': 'inf_target_taken_up', 'val': 0.25}
        ],
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'health', 'val': 0.15}
    }

    db['Rosa'] = {
        'troop_class': 2, 'max_exp_pct': 370.30, 'max_widget_pct': 92.50,
        'skill1': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg', 'val': 0.50},
        'skill2': {'type': 'enemy_dmg_down', 'val': 0.20},
        'skill3': {'type': 'class_atk_buff', 'target_class': 2, 'val': 0.30},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'lethality', 'val': 0.15}
    }
    db['Margot'] = {
        'troop_class': 1, 'max_exp_pct': 370.30, 'max_widget_pct': 92.50,
        'skill1': {'type': 'special_stat', 'stat': 'atk', 'val': 0.25},
        'skill2': {'type': 'dodge_chance', 'val': 0.20},
        'skill3': {'type': 'proc', 'chance': 0.25, 'target_class': 1, 'effect': 'double_strike', 'val': 2.00},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'lethality', 'val': 0.15}
    }

    # --- GEN 5 ---
    db['Long Fei'] = {
        'troop_class': 0, 'max_exp_pct': 444.36, 'max_widget_pct': 111.0,
        'skill1': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg_reduction', 'val': 0.50, 'unique_id': 'shared_dmg_reduct_50'},
        'skill2': {'type': 'special_stat', 'stat': 'def', 'val': 0.25},
        'skill3': {'type': 'proc', 'chance': 0.25, 'effect': 'dmg', 'val': 1.00},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'atk', 'val': 0.15}
    }
    db['Vivian'] = {
        'troop_class': 2, 'max_exp_pct': 444.36, 'max_widget_pct': 111.0,
        'skill1': {'type': 'enemy_taken_up', 'val': 0.25},
        'skill2': [
            {'type': 'periodic_proc', 'interval': 4, 'effect': 'dmg', 'val': 1.00},
            {'type': 'periodic_proc', 'interval': 4, 'effect': 'enemy_taken_up', 'val': 0.15}
        ],
        'skill3': {'type': 'periodic_proc', 'interval': 4, 'target_class': 2, 'effect': 'dmg', 'val': 0.60},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'defense', 'val': 0.15}
    }
    db['Thrud'] = {
        'troop_class': 1, 'max_exp_pct': 444.36, 'max_widget_pct': 111.00,
        'skill1': [
            {'type': 'class_dmg_reduct', 'targets': [0, 2], 'val': 0.15},
            {'type': 'class_dmg_buff', 'buffs': [0.15, 0.0, 0.15]}
        ],
        'skill2': {'type': 'proc', 'chance': 0.20, 'target_class': 1, 'effect': 'dmg', 'val': 1.00},
        'skill3': [
            {'type': 'periodic_proc', 'interval': 4, 'req_class': 1, 'effect': 'dmg', 'val': 0.25, 'duration': 2, 'unique_id': 'thrud_ag_dmg'},
            {'type': 'periodic_proc', 'interval': 4, 'req_class': 1, 'effect': 'dmg_reduction', 'val': 0.25, 'duration': 2, 'unique_id': 'thrud_ag_def'}
        ],
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'lethality', 'val': 0.15}
    }

    # --- GEN 6 ---
    db['Sophie'] = {
        'troop_class': 1, 'max_exp_pct': 540.43, 'max_widget_pct': 133.50,
        'skill1': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg_reduction', 'val': 0.50, 'unique_id': 'shared_dmg_reduct_50'},
        'skill2': {'type': 'proc', 'chance': 0.25, 'target_class': 1, 'effect': 'dmg', 'val': 2.00, 'unique_id': 'sophie_terror'},
        'skill3': {'type': 'proc', 'chance': 0.25, 'requires_uid': 'sophie_terror', 'effect': 'dmg', 'val': 0.75, 'bear_disabled': True},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'lethality', 'val': 0.15}
    }
    # --- TRITON (S3 is +20% Inf HP, +30% Cav/Arc HP) ---
    db['Triton'] = {
        'troop_class': 0, 'max_exp_pct': 540.43, 'max_widget_pct': 133.50,
        'skill1': {'type': 'special_stat', 'stat': 'def', 'val': 0.25},
        'skill2': {'type': 'dmg', 'val': 0.12},
        'skill3': {'type': 'class_hp_buff', 'buffs': [0.20, 0.30, 0.30]},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'defense', 'val': 0.15}
    }
    db['Yang'] = {
        'troop_class': 2, 'max_exp_pct': 540.43, 'max_widget_pct': 133.50,
        'skill1': {'type': 'periodic_proc', 'interval': 4, 'effect': 'dmg', 'val': 1.00},
        'skill2': {'type': 'proc', 'chance': 0.40, 'target_class': 2, 'effect': 'dmg', 'val': 1.00},
        'skill3': {'type': 'proc', 'chance': 0.40, 'effect': 'dmg', 'val': 0.50},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'lethality', 'val': 0.15}
    }


        # --- GEN 7 ---
    # --- CHARLES (S1 is -20% Enemy Lethality, separate channel from Enemy Attack Down) ---
    db['Charles'] = {
        'troop_class': 0, 'max_exp_pct': 650.52, 'max_widget_pct': 160.50,
        'skill1': {'type': 'enemy_leth_down', 'val': 0.20},
        'skill2': {'type': 'dmg_reduction', 'val': 0.20},
        'skill3': {'type': 'special_stat', 'stat': 'hp', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'health', 'val': 0.15}
    }
    db['Ava'] = {
        'troop_class': 1, 'max_exp_pct': 650.52, 'max_widget_pct': 160.50,
        'skill1': {'type': 'enemy_def_down', 'val': 0.25},
        'skill2': {'type': 'periodic_proc', 'interval': 4, 'duration': 2, 'effect': 'enemy_taken_up', 'val': 0.50, 'unique_id': 'ava_chiaroscuro'},
        'skill3': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25},
        'widget': {'has_widget': True, 'scenario': 'rally', 'type': 'lethality', 'val': 0.15}
    }
    db['Wee & Woo'] = {
        'troop_class': 2, 'max_exp_pct': 650.52, 'max_widget_pct': 160.50,
        'skill1': [{'type': 'special_stat', 'stat': 'atk', 'val': 0.15}, {'type': 'special_stat', 'stat': 'leth', 'val': 0.10}],
        'skill2': {'type': 'vs_class_dmg_buff', 'buffs': [0.25, 0.0, 0.30]},
        'skill3': {'type': 'proc', 'chance': 0.50, 'effect': 'dmg', 'val': 0.50},
        'widget': {'has_widget': True, 'scenario': 'garrison', 'type': 'atk', 'val': 0.15}
    }



    # --- EPIC JOINERS (Fixed S1/S2 channels & stats) ---
    db['Gordon']  = {'troop_class': 1, 'max_exp_pct': 140.11, 'max_widget_pct': 0.0, 'skill1': {'type': 'special_stat', 'stat': 'hp', 'val': 0.25},   'skill2': {'type': 'special_stat', 'stat': 'atk', 'val': 0.25}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    db['Fahd']    = {'troop_class': 1, 'max_exp_pct': 200.16, 'max_widget_pct': 0.0, 'skill1': {'type': 'enemy_dmg_down', 'val': 0.20},               'skill2': {'type': 'none'}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    db['Chenko']  = {'troop_class': 1, 'max_exp_pct': 200.16, 'max_widget_pct': 0.0, 'skill1': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25}, 'skill2': {'type': 'dmg_reduction', 'val': 0.20}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    db['Yaenwoo'] = {'troop_class': 2, 'max_exp_pct': 140.11, 'max_widget_pct': 0.0, 'skill1': {'type': 'special_stat', 'stat': 'leth', 'val': 0.25}, 'skill2': {'type': 'none'}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    db['Howard']  = {'troop_class': 0, 'max_exp_pct': 140.11, 'max_widget_pct': 0.0, 'skill1': {'type': 'dmg_reduction', 'val': 0.20},                'skill2': {'type': 'enemy_dmg_down', 'val': 0.20}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    db['Amane']   = {'troop_class': 2, 'max_exp_pct': 140.11, 'max_widget_pct': 0.0, 'skill1': {'type': 'special_stat', 'stat': 'atk', 'val': 0.25},  'skill2': {'type': 'none'}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    db['Quinn']   = {'troop_class': 2, 'max_exp_pct': 140.11, 'max_widget_pct': 0.0, 'skill1': {'type': 'dmg_reduction', 'val': 0.20},                'skill2': {'type': 'proc', 'chance': 0.50, 'effect': 'dmg', 'val': 0.50}, 'skill3': {'type': 'none'}, 'widget': {'has_widget': False}}
    return db


class SideCombatState:
    def __init__(self):
        self.procs = []
        self.dodge = 0.0
        self.base_dmg_up = 0.0
        self.base_enemy_taken_up = 0.0
        self.base_dmg_reduct_sum = 0.0        # Howard, Quinn, Eric S2, Charles S2, Chenko S2
        self.base_enemy_atk_down_sum = 0.0    # Eric S1, Fahd S1, Rosa S2, Howard S2
        self.base_enemy_leth_down_sum = 0.0   # Charles S1
        self.base_class_reduct_sum = np.zeros(3)  # Thrud S1 (Inf/Arc)
        self.class_atk_mod = np.zeros(3)      # Rosa S3 (Arc)
        self.class_dmg_up = np.zeros(3)
        self.class_hp_mod = np.zeros(3)       # Triton S3 ([0.20, 0.30, 0.30])
        self.special_stats = np.zeros(4)      # [atk, def, leth, hp] multiplicative combat buckets
        self.active_timed_effects = []
        self.enemy_att_mult = 1.0
        self.class_reduct = np.ones(3)
        self.enemy_def_down = 0.0             # Ava S1
        self.vs_class_dmg_up = np.zeros(3)    # Wee & Woo S2
        self.round_atk_mult = np.ones(3)      # Petra S2 (per-class ratio w/ Rosa S3)
        self.inf_target_taken_up = 0.0        # Alcar S3 frontline debuff

    def register_skills_from_hero(self, hero_dict, skill_scale=1.0):
        if not hero_dict: return
        for s_key in ['skill1', 'skill2', 'skill3']:
            sk = hero_dict.get(s_key)
            if not sk: continue
            if isinstance(sk, list):
                for sub in sk: self._parse_single_skill(sub, skill_scale)
            else: self._parse_single_skill(sk, skill_scale)

    def register_joiner_skill(self, hero_dict):
        if not hero_dict or 'skill1' not in hero_dict: return
        sk = hero_dict['skill1']
        if isinstance(sk, list):
            for sub in sk: self._parse_single_skill(sub)
        else: self._parse_single_skill(sk)

    def _parse_single_skill(self, skill, skill_scale=1.0):
        stype = skill.get('type')
        val = skill.get('val', 0.0) * skill_scale

        if stype in ['dodge', 'dodge_chance']:
            self.dodge = 1.0 - ((1.0 - self.dodge) * (1.0 - val))
        elif stype == 'dmg':
            self.base_dmg_up += val
        elif stype == 'class_atk_buff':
            self.class_atk_mod[skill.get('target_class', 2)] += val
        elif stype == 'class_dmg_buff':
            self.class_dmg_up += np.array(skill.get('buffs', [0.0, 0.0, 0.0])) * skill_scale
        elif stype == 'class_hp_buff':
            self.class_hp_mod += np.array(skill.get('buffs', [0.0, 0.0, 0.0])) * skill_scale
        elif stype == 'enemy_taken_up':
            self.base_enemy_taken_up += val
        elif stype == 'dmg_reduction':
            self.base_dmg_reduct_sum += val
        elif stype == 'class_dmg_reduct':
            for t in skill.get('targets', [0, 1, 2]):
                self.base_class_reduct_sum[t] += val
        elif stype == 'enemy_dmg_down':
            self.base_enemy_atk_down_sum += val
        elif stype == 'enemy_leth_down':
            self.base_enemy_leth_down_sum += val
        elif stype == 'special_stat':
            stat_idx = {'atk': 0, 'def': 1, 'defense': 1, 'leth': 2, 'lethality': 2, 'hp': 3, 'health': 3}.get(skill.get('stat'))
            if stat_idx is not None:
                self.special_stats[stat_idx] += val
        elif stype in ['proc', 'periodic_proc', 'timed_shield']:
            uid = skill.get('unique_id')
            if uid and any(p.get('unique_id') == uid for p in self.procs):
                return  # Duplicate chance-based skills (e.g., 2nd Petra) do not stack
            scaled_proc = dict(skill)
            scaled_proc['val'] = val
            self.procs.append(scaled_proc)
        elif stype == 'enemy_def_down':
            self.enemy_def_down += val
        elif stype == 'vs_class_dmg_buff':
            self.vs_class_dmg_up += np.array(skill.get('buffs', [0.0, 0.0, 0.0])) * skill_scale
        elif stype == 'inf_target_taken_up':
            self.inf_target_taken_up += val

    def roll_round_procs(self, round_idx, alive_classes=3, alive_set=None):
        round_dmg_bonus = self.base_dmg_up
        class_dmg_bonus = np.zeros(3)
        enemy_taken_bonus = self.base_enemy_taken_up
        round_atk_bonus = 0.0
        round_reduct = 1.0 / (
            (1.0 + self.base_dmg_reduct_sum)
            * (1.0 + self.base_enemy_atk_down_sum)
            * (1.0 + self.base_enemy_leth_down_sum)
        )

        self.enemy_att_mult = 1.0
        self.class_reduct = 1.0 / (1.0 + self.base_class_reduct_sum)

        self.active_timed_effects = [
            eff for eff in self.active_timed_effects if eff['expires_after'] >= round_idx
        ]
        applied_uniques = set()

        for proc in self.procs:
            ptype = proc.get('type')
            triggered = False

            if ptype == 'proc':
                req_uid = proc.get('requires_uid')
                if req_uid:
                    triggered = (req_uid in applied_uniques)
                else:
                    base_chance = proc.get('chance', 0.0)
                    eff_chance = 1.0 - ((1.0 - base_chance) ** alive_classes) if (proc.get('per_troop_type', False) and alive_classes > 0) else base_chance
                    if np.random.rand() < eff_chance:
                        triggered = True
            elif ptype == 'timed_shield' and (round_idx % proc.get('interval', 5) == 0):
                triggered = True
            elif ptype == 'periodic_proc' and (round_idx % proc.get('interval', 4) == 0):
                req_c = proc.get('req_class', None)
                if req_c is None or alive_set is None or req_c in alive_set:
                    triggered = True

            if triggered:
                uid = proc.get('unique_id')
                duration = proc.get('duration', 1)
                eff = 'timed_shield' if ptype == 'timed_shield' else proc.get('effect')

                if duration > 1:
                    key = uid if uid else id(proc)
                    self.active_timed_effects = [e for e in self.active_timed_effects if e['key'] != key]
                    self.active_timed_effects.append({
                        'key': key, 'effect': eff, 'val': proc.get('val', 0.0),
                        'target_class': proc.get('target_class', None),
                        'targets': proc.get('targets', [0, 1, 2]),
                        'expires_after': round_idx + duration - 1
                    })
                else:
                    if uid:
                        if uid in applied_uniques:
                            continue
                        applied_uniques.add(uid)
                    val = proc.get('val', 0.0)
                    t_class = proc.get('target_class', None)
                    if eff in ['dmg', 'double_strike']:
                        if t_class is not None: class_dmg_bonus[t_class] += val
                        else: round_dmg_bonus += val
                    elif eff == 'enemy_taken_up':
                        enemy_taken_bonus += val
                    elif eff == 'dmg_reduction':
                        round_reduct *= max(0.0, 1.0 - val)
                    elif eff in ['enemy_leth_down', 'enemy_atk_down']:
                        self.enemy_att_mult /= (1.0 + val)
                    elif eff == 'timed_shield':
                        for t in proc.get('targets', [0, 1, 2]):
                            self.class_reduct[t] /= (1.0 + val)
                    elif eff == 'atk':
                        round_atk_bonus += val

        for active in self.active_timed_effects:
            eff, val, t_class = active['effect'], active['val'], active['target_class']
            if eff in ['dmg', 'double_strike']:
                if t_class is not None: class_dmg_bonus[t_class] += val
                else: round_dmg_bonus += val
            elif eff == 'enemy_taken_up':
                enemy_taken_bonus += val
            elif eff == 'dmg_reduction':
                round_reduct *= max(0.0, 1.0 - val)
            elif eff in ['enemy_leth_down', 'enemy_atk_down']:
                self.enemy_att_mult /= (1.0 + val)
            elif eff == 'timed_shield':
                for t in active.get('targets', [0, 1, 2]):
                    self.class_reduct[t] /= (1.0 + val)
            elif eff == 'atk':
                round_atk_bonus += val

        base_spec_atk = 1.0 + self.special_stats[0] + self.class_atk_mod
        self.round_atk_mult = (base_spec_atk + round_atk_bonus) / base_spec_atk
        return round_dmg_bonus, class_dmg_bonus, enemy_taken_bonus, round_reduct

 
def apply_tg_troop_skills(attacker_idx, target_idx, att_tg, def_tg, base_dmg):
    """Applies TG3/TG5/TG8 active troop skills during each squad's strike."""
    dmg = base_dmg

    # --- Attacker Offensive TG Skills ---
    if attacker_idx == 1 and att_tg >= 3:
        # Cavalry: Assault Lance (TG3 Lv1 / TG5 Lv2 double damage proc)
        lance_chance = 0.15 if att_tg >= 5 else 0.10
        if np.random.rand() < lance_chance:
            dmg *= 2.0

    elif attacker_idx == 2:
        # Archers: Base Volley (10% chance to attack twice)
        if np.random.rand() < 0.10:
            dmg *= 2.0
        # Archers: Howling Wind (TG3/TG5) + TG8 Truegold Wind (+25% extra dmg when active)
        if att_tg >= 3:
            wind_chance = 0.25 if att_tg >= 5 else 0.15
            if np.random.rand() < wind_chance:
                wind_mult = 1.75 if att_tg >= 8 else 1.50
                dmg *= wind_mult


    # --- Defender Defensive TG Skills ---
    if target_idx == 0 and def_tg >= 3:
        # Infantry: Unyielding Shield (TG3 Lv1 / TG5 Lv2) + TG8 Immortalists (-10% extra dmg when active)
        shield_chance = 0.375 if def_tg >= 5 else 0.25
        if np.random.rand() < shield_chance:
            shield_reduct = 0.40 if def_tg >= 8 else (0.30 if def_tg >= 5 else 0.20)
            dmg *= (1.0 - shield_reduct)

    elif target_idx == 1 and def_tg >= 8:
        # Cavalry: TG8 Warding Impaler (10% chance of taking half damage when under attack)
        if np.random.rand() < 0.10:
            dmg *= 0.50

    return dmg

# =========================================================================
# --- COMPLETE SIMULATOR ENGINE ---
# =========================================================================
def kingshot_multirally_sim2(rally_waves, garrison, max_rounds=200):
    cav_backline_split = 0.20
    hero_db = load_hero_db()
    current_garrison = garrison.clone()

    counter_matrix = np.array([
        [1.0, 1.1, 0.9],
        [0.9, 1.0, 1.1],
        [1.1, 0.9, 1.0]
    ])

    wave_logs = []

    def apply_widgets_and_specials(side, state, scenario_name):
        w_buckets = np.zeros(4)  # [atk, def, leth, hp]
        apply_active_w = not getattr(side, 'stats_include_active_widgets', False)
        for idx, h_name in enumerate(side.leader_heroes):
            if h_name in hero_db:
                s_lvl = side.leader_stars[idx] if (side.leader_stars and idx < len(side.leader_stars)) else 5
                if isinstance(s_lvl, (tuple, list)):
                    s_lvl = s_lvl[0]
                sk_scale = STAR_SKILL_SCALE.get(max(0, min(5, int(s_lvl))), 1.0)
                state.register_skills_from_hero(hero_db[h_name], skill_scale=sk_scale)

                if apply_active_w:
                    w = hero_db[h_name].get('widget', {})
                    w_lvl = side.widget_levels[idx] if idx < len(side.widget_levels) else 0
                    if w.get('has_widget') and w.get('scenario') == scenario_name and w_lvl > 0:
                        wt = w['type']
                        wv = get_active_widget_skill_val(w_lvl, w.get('val', 0.15))
                        if wv > 0:
                            if wt == 'atk': w_buckets[0] += wv
                            elif wt in ['def', 'defense']: w_buckets[1] += wv
                            elif wt in ['leth', 'lethality']: w_buckets[2] += wv
                            elif wt in ['hp', 'health']: w_buckets[3] += wv
                            elif wt == 'dodge': state.dodge = 1.0 - ((1.0 - state.dodge) * (1.0 - wv))


        for h_name in side.supporter_heroes[:4]:
            if h_name in hero_db:
                state.register_joiner_skill(hero_db[h_name])

        # Apply multiplicative combat buckets (Widgets + Joiner Expedition Skills)
        for col in range(4):
            if w_buckets[col] > 0:
                side.ui_multipliers[:, col] *= (1.0 + w_buckets[col])
            if col == 0:
                side.ui_multipliers[:, 0] *= (1.0 + state.special_stats[0] + state.class_atk_mod)
            elif col == 3:
                side.ui_multipliers[:, 3] *= (1.0 + state.special_stats[3] + state.class_hp_mod)
            elif state.special_stats[col] > 0:
                side.ui_multipliers[:, col] *= (1.0 + state.special_stats[col])



    for wave_data in rally_waves:
        attacker = wave_data.clone()
        defender = current_garrison.clone()   # <-- Fresh copy so Wave 2 doesn't double-multiply widgets/joiners
        a_state = SideCombatState()
        d_state = SideCombatState()

        apply_widgets_and_specials(attacker, a_state, 'rally')
        apply_widgets_and_specials(defender, d_state, 'garrison')

        a_att_power = (attacker.true_base_stats[:, 0] * attacker.ui_multipliers[:, 0] *
                       attacker.true_base_stats[:, 2] * attacker.ui_multipliers[:, 2]) / 100.0
        d_att_power = (defender.true_base_stats[:, 0] * defender.ui_multipliers[:, 0] *
                       defender.true_base_stats[:, 2] * defender.ui_multipliers[:, 2]) / 100.0

        a_def_pool = (attacker.true_base_stats[:, 1] * attacker.ui_multipliers[:, 1] *
                      attacker.true_base_stats[:, 3] * attacker.ui_multipliers[:, 3]) / 100.0
        d_def_pool = (defender.true_base_stats[:, 1] * defender.ui_multipliers[:, 1] *
                      defender.true_base_stats[:, 3] * defender.ui_multipliers[:, 3]) / 100.0


        a_troops = np.copy(attacker.troops)
        d_troops = np.copy(current_garrison.troops)
        army_min = min(np.sum(a_troops), np.sum(d_troops))

        for r in range(1, max_rounds + 1):
            if np.sum(a_troops) <= 0 or np.sum(d_troops) <= 0 or army_min <= 0:
                break

            d_alive = np.where(d_troops > 0)[0]
            a_alive = np.where(a_troops > 0)[0]
            if len(d_alive) == 0 or len(a_alive) == 0:
                break

            d_front = d_alive[0]
            a_front = a_alive[0]

            a_dmg_bonus, a_class_dmg, a_taken_bonus, a_reduct = a_state.roll_round_procs(r, len(a_alive), set(a_alive))
            d_dmg_bonus, d_class_dmg, d_taken_bonus, d_reduct = d_state.roll_round_procs(r, len(d_alive), set(d_alive))

            # Simultaneous casualty accumulation (matches in-game turn resolution)
            d_losses = np.zeros(3)
            a_losses = np.zeros(3)

            for idx in range(3):
                if a_troops[idx] > 0:
                    d_target = d_alive[-1] if (idx == 1 and len(d_alive) > 1 and np.random.rand() < cav_backline_split) else d_front
                    army_factor_a = math.sqrt(a_troops[idx] * army_min)
                    type_bonus_a = counter_matrix[idx, d_target]
                    # Attacker strike:
                    a_carpe = a_state.inf_target_taken_up if (a_troops[0] > 0 and d_target == d_front) else 0.0
                    a_dmg_total = 1.0 + a_dmg_bonus + a_state.vs_class_dmg_up[d_target] + a_state.class_dmg_up[idx] + a_class_dmg[idx]
                    total_dmg_mult_a = a_dmg_total * (1.0 + a_taken_bonus + a_carpe) * a_state.round_atk_mult[idx]

                    dmg_a = (army_factor_a * (a_att_power[idx] / d_def_pool[d_target]) * type_bonus_a * total_dmg_mult_a) / 100.0
                    dmg_a *= (1.0 + a_state.enemy_def_down) * d_reduct * d_state.class_reduct[d_target] * d_state.enemy_att_mult
                    dmg_a = apply_tg_troop_skills(idx, d_target, attacker.tg_level, current_garrison.tg_level, dmg_a)
                    if np.random.rand() < d_state.dodge: dmg_a = 0.0
                    d_losses[d_target] += math.ceil(dmg_a)

                if d_troops[idx] > 0:
                    a_target = a_alive[-1] if (idx == 1 and len(a_alive) > 1 and np.random.rand() < cav_backline_split) else a_front
                    army_factor_d = math.sqrt(d_troops[idx] * army_min)
                    type_bonus_d = counter_matrix[idx, a_target]
                    # Defender strike:
                    d_carpe = d_state.inf_target_taken_up if (d_troops[0] > 0 and a_target == a_front) else 0.0
                    d_dmg_total = 1.0 + d_dmg_bonus + d_state.vs_class_dmg_up[a_target] + d_state.class_dmg_up[idx] + d_class_dmg[idx]
                    total_dmg_mult_d = d_dmg_total * (1.0 + d_taken_bonus + d_carpe) * d_state.round_atk_mult[idx]

                    dmg_d = (army_factor_d * (d_att_power[idx] / a_def_pool[a_target]) * type_bonus_d * total_dmg_mult_d) / 100.0
                    dmg_d *= (1.0 + d_state.enemy_def_down) * a_reduct * a_state.class_reduct[a_target] * a_state.enemy_att_mult
                    dmg_d = apply_tg_troop_skills(idx, a_target, current_garrison.tg_level, attacker.tg_level, dmg_d)
                    if np.random.rand() < a_state.dodge: dmg_d = 0.0
                    a_losses[a_target] += math.ceil(dmg_d)

            d_troops = np.maximum(0.0, d_troops - d_losses)
            a_troops = np.maximum(0.0, a_troops - a_losses)

        wave_logs.append({
            'attacker_surviving': a_troops,
            'defender_surviving': d_troops
        })
        current_garrison.troops = d_troops

    return current_garrison, wave_logs
# =========================================================================
# --- BEAR TRAP 10-ROUND DAMAGE ENGINE & EXACT RATIO SOLVER ---
# =========================================================================
def _normalize_3(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return [int(v) for v in val[:3]]
    return [int(val)] * 3

def _get_bear_base_troop_stats(tier=10, tg_level=5):
    """
    Returns [Inf, Cav, Arc] base (Attack, Lethality) for Bear Trap.
    Accepts either a single int or a 3-element list [inf, cav, arc] for tier and tg_level.
    """
    tiers = _normalize_3(tier)
    tgs = _normalize_3(tg_level)
    t6_atk = np.array([243.0, 730.0, 974.0], dtype=float)
    base_atk = np.zeros(3, dtype=float)
    for i in range(3):
        tier_mult = 1.14 ** (tiers[i] - 6)
        tg_mult = 1.0 + (0.05 * tgs[i])
        base_atk[i] = t6_atk[i] * tier_mult * tg_mult
    if tgs[2] >= 8:
        base_atk[2] *= 1.04  # TG8 Truegold Wind: +4% basic Archer Attack
    base_leth = np.array([10.0, 10.0, 10.0], dtype=float)
    return base_atk, base_leth




def _collect_bear_offensive_kit(leader_heroes, supporter_heroes, widget_levels, leader_stars, stats_include_active_widgets, hero_db):
    """Extracts only offensive modifiers that apply against the Bear (Infantry target, 10 rounds)."""
    kit = {
        "special_atk": 0.0,
        "special_leth": 0.0,
        "w_atk": 0.0,
        "w_leth": 0.0,
        "class_atk_mod": np.zeros(3, dtype=float),
        "base_dmg_up": 0.0,
        "class_dmg_up": np.zeros(3, dtype=float),
        "vs_inf_dmg_up": 0.0,
        "base_enemy_taken_up": 0.0,
        "enemy_def_down": 0.0,
        "procs": [],
        "class_extra_dmg_up": np.zeros(3, dtype=float),
    }

    def _parse(sk, scale):
        if not sk:
            return
        if isinstance(sk, list):
            for sub in sk:
                _parse(sub, scale)
            return
        if not isinstance(sk, dict) or sk.get("bear_disabled", False):
            return
        stype = sk.get("type")
        val = sk.get("val", 0.0) * scale

        if stype == "dmg":
            kit["base_dmg_up"] += val
        elif stype == "class_atk_buff":
            kit["class_atk_mod"][sk.get("target_class", 2)] += val
        elif stype == "class_dmg_buff":
            kit["class_dmg_up"] += np.array(sk.get("buffs", [0.0, 0.0, 0.0]), dtype=float) * scale
        elif stype == "vs_class_dmg_buff":
            buffs = sk.get("buffs", [0.0, 0.0, 0.0])
            kit["vs_inf_dmg_up"] += float(buffs[0]) * scale  # Bear is Infantry (index 0)
        elif stype in ("enemy_taken_up", "inf_target_taken_up"):
            kit["base_enemy_taken_up"] += val

        elif stype == "enemy_def_down":
            kit["enemy_def_down"] += val
        elif stype == "special_stat":
            stat_k = sk.get("stat")
            if stat_k == "atk":
                kit["special_atk"] += val
            elif stat_k in ("leth", "lethality"):
                kit["special_leth"] += val
        elif stype in ("proc", "periodic_proc"):
            eff = sk.get("effect")
            if eff in ("dmg", "class_dmg", "double_strike", "enemy_taken_up", "atk"):
                p = dict(sk)
                p["val"] = val
                uid = sk.get("unique_id")
                if uid and any(x.get("unique_id") == uid for x in kit["procs"]):
                    return

                kit["procs"].append(p)
        elif stype == "class_extra_dmg":
            kit["class_extra_dmg_up"] += np.array(sk.get("buffs", [0.0, 0.0, 0.0]), dtype=float) * scale

        

        

    # 1. Lead Heroes (Skills 1–3 scaled by Star Level + Active Rally Widget if not baked in)
    for idx, h_name in enumerate(leader_heroes[:3]):
        if h_name not in hero_db:
            continue
        h = hero_db[h_name]
        s_lvl = leader_stars[idx] if (leader_stars and idx < len(leader_stars)) else 5
        if isinstance(s_lvl, (tuple, list)):
            s_lvl = s_lvl[0]
        sk_scale = STAR_SKILL_SCALE.get(max(0, min(5, int(s_lvl))), 1.0)
        for s_key in ("skill1", "skill2", "skill3"):
            _parse(h.get(s_key), sk_scale)

        if not stats_include_active_widgets:
            w = h.get("widget", {})
            w_lvl = widget_levels[idx] if (widget_levels and idx < len(widget_levels)) else 0
            if w.get("has_widget") and w.get("scenario") == "rally" and w_lvl > 0:
                wv = get_active_widget_skill_val(w_lvl, w.get("val", 0.15))
                if w.get("type") == "atk":
                    kit["w_atk"] += wv
                elif w.get("type") in ("leth", "lethality"):
                    kit["w_leth"] += wv

    # 2. Joiner Heroes (Skill 1 only, max Lv 5)
    for h_name in supporter_heroes[:4]:
        if h_name in hero_db:
            _parse(hero_db[h_name].get("skill1"), 1.0)

    return kit


def optimize_bear_ratio(
    total_troops, stats_mat, leader_heroes, supporter_heroes,
    tier=10, tg_level=5, widget_levels=None, leader_stars=None,
    stats_include_active_widgets=True, trap_lvl=5, min_inf_pct=0.01, hero_db=None, stats_include_hero_cards=None
):
    """
    Analytically solves the exact Bear Trap troop ratio maximizing sum(W_i * sqrt(n_i)).
    By Lagrange multipliers, optimal n_i is strictly proportional to W_i^2.
    """
    db = hero_db if hero_db is not None else load_hero_db()
    kit = _collect_bear_offensive_kit(
        leader_heroes, supporter_heroes, widget_levels, leader_stars, stats_include_active_widgets, db
    )
    base_atk, base_leth = _get_bear_base_troop_stats(tier, tg_level)
    trap_atk_bonus = 5.0 * int(trap_lvl)
    mat = np.array(stats_mat, dtype=float)

    inc_cards = stats_include_active_widgets if stats_include_hero_cards is None else stats_include_hero_cards
    if not inc_cards:
        for idx, h_name in enumerate(leader_heroes[:3]):
            s_val = leader_stars[idx] if (leader_stars and idx < len(leader_stars)) else 5
            st_i, sub_i = (int(s_val[0]), int(s_val[1])) if isinstance(s_val, (tuple, list)) else (int(s_val), 0)
            w_lvl = widget_levels[idx] if (widget_levels and idx < len(widget_levels)) else 0
            t_cls, exp_pct, wid_pct = get_hero_card_bonuses(h_name, st_i, sub_i, w_lvl, db)
            if t_cls is not None:
                mat[t_cls, 0] += exp_pct
                mat[t_cls, 2] += wid_pct


    # Expected average proc contribution per class over 10 rounds
    exp_dmg_up = kit["base_dmg_up"] + kit["vs_inf_dmg_up"]
    exp_class_dmg = np.copy(kit["class_dmg_up"])
    exp_atk_proc = 0.0
    for p in kit["procs"]:
        if p.get("type") == "periodic_proc":
            interval = max(1, int(p.get("interval", 4)))
            dur = max(1, int(p.get("duration", 1)))
            active_r = {r_n + d for r_n in range(1, 11) if r_n % interval == 0 for d in range(dur) if r_n + d <= 10}
            uptime = len(active_r) / 10.0
        else:
            base_ch = float(p.get("chance", 0.0))
            ch = (1.0 - ((1.0 - base_ch) ** 3)) if p.get("per_troop_type", False) else base_ch
            dur = max(1, int(p.get("duration", 1)))
            uptime = 1.0 - ((1.0 - ch) ** dur)
        eff = p.get("effect")
        t_cls = p.get("target_class", None)
        if eff in ("class_dmg", "double_strike") or (eff == "dmg" and t_cls is not None):
            exp_class_dmg[int(t_cls if t_cls is not None else 0)] += p["val"] * uptime
        elif eff == "dmg":
            exp_dmg_up += p["val"] * uptime
        elif eff == "atk":
            exp_atk_proc += p["val"] * uptime


    type_bonus = np.array([1.0, 1.0, 1.10], dtype=float)  # Archers +10% vs Bear Infantry

    # Expected average multipliers from T10 / Truegold troop combat skills (synced with PvP)
    tgs = _normalize_3(tg_level)
    cav_tg, arc_tg = tgs[1], tgs[2]

    cav_lance_ch = 0.15 if cav_tg >= 5 else (0.10 if cav_tg >= 3 else 0.0)
    cav_skill_mult = 1.0 + cav_lance_ch
    arc_skill_mult = 1.10
    if arc_tg >= 3:
        wind_ch = 0.25 if arc_tg >= 5 else 0.15
        wind_bonus = 0.75 if arc_tg >= 8 else 0.50
        arc_skill_mult *= (1.0 + wind_ch * wind_bonus)
    exp_troop_skill = np.array([1.0, cav_skill_mult, arc_skill_mult], dtype=float)


    weights = np.zeros(3, dtype=float)
    for i in range(3):
        eff_atk = base_atk[i] * (1.0 + (mat[i, 0] + trap_atk_bonus) / 100.0) * (1.0 + kit["special_atk"] + kit["class_atk_mod"][i] + exp_atk_proc) * (1.0 + kit["w_atk"])
        eff_leth = base_leth[i] * (1.0 + mat[i, 2] / 100.0) * (1.0 + kit["special_leth"]) * (1.0 + kit["w_leth"])
        weights[i] = eff_atk * eff_leth * type_bonus[i] * exp_troop_skill[i] * (1.0 + exp_dmg_up + exp_class_dmg[i])





    w_sq = weights ** 2
    ratios = w_sq / max(1e-12, float(np.sum(w_sq)))

    if min_inf_pct > 0 and ratios[0] < min_inf_pct:
        rem = 1.0 - min_inf_pct
        ca_sum = max(1e-12, ratios[1] + ratios[2])
        ratios = np.array([min_inf_pct, rem * (ratios[1] / ca_sum), rem * (ratios[2] / ca_sum)])

    inf_cnt = int(round(total_troops * ratios[0]))
    cav_cnt = int(round(total_troops * ratios[1]))
    arc_cnt = max(0, int(total_troops) - inf_cnt - cav_cnt)
    return [inf_cnt, cav_cnt, arc_cnt], ratios * 100.0


def simulate_bear_trap(
    troops, stats_mat, leader_heroes, supporter_heroes,
    tier=10, tg_level=5, widget_levels=None, leader_stars=None,
    stats_include_active_widgets=True, trap_lvl=5, runs=200, hero_db=None,
    valora_pct=0.0, stats_include_hero_cards=None
):
    """
    Runs a 10-round Monte Carlo Bear Trap simulation (5,000 Infantry Bear, 8.3333 eff defense).
    Returns dict with avg_damage, p10, p90, and per-class damage breakdown.
    """
    db = hero_db if hero_db is not None else load_hero_db()
    kit = _collect_bear_offensive_kit(
        leader_heroes, supporter_heroes, widget_levels, leader_stars, stats_include_active_widgets, db
    )
    base_atk, base_leth = _get_bear_base_troop_stats(tier, tg_level)
    trap_atk_bonus = 5.0 * int(trap_lvl)
    mat = np.array(stats_mat, dtype=float)
    tr = np.array(troops, dtype=float)

    inc_cards = stats_include_active_widgets if stats_include_hero_cards is None else stats_include_hero_cards
    if not inc_cards:
        for idx, h_name in enumerate(leader_heroes[:3]):
            s_val = leader_stars[idx] if (leader_stars and idx < len(leader_stars)) else 5
            st_i, sub_i = (int(s_val[0]), int(s_val[1])) if isinstance(s_val, (tuple, list)) else (int(s_val), 0)
            w_lvl = widget_levels[idx] if (widget_levels and idx < len(widget_levels)) else 0
            t_cls, exp_pct, wid_pct = get_hero_card_bonuses(h_name, st_i, sub_i, w_lvl, db)
            if t_cls is not None:
                mat[t_cls, 0] += exp_pct
                mat[t_cls, 2] += wid_pct


    total_tr = float(np.sum(tr))
    if total_tr <= 0:
        return {"avg_damage": 0.0, "p10": 0.0, "p90": 0.0, "class_avg": np.zeros(3)}

    bear_def = 8.3333333
    army_min = min(total_tr, 5000.0)
    army_factors = np.sqrt(np.maximum(0.0, tr) * army_min)
    type_bonus = np.array([1.0, 1.0, 1.10], dtype=float)

    base_round_dmg = np.zeros(3, dtype=float)
    for i in range(3):
        eff_atk = (
            base_atk[i]
            * (1.0 + (mat[i, 0] + trap_atk_bonus) / 100.0)
            * (1.0 + kit["special_atk"] + kit["class_atk_mod"][i])
            * (1.0 + kit["w_atk"])
        )
        eff_leth = base_leth[i] * (1.0 + mat[i, 2] / 100.0) * (1.0 + kit["special_leth"]) * (1.0 + kit["w_leth"])
        eff_power = (eff_atk * eff_leth) / 100.0
        base_round_dmg[i] = (army_factors[i] * (eff_power / bear_def) / 100.0) * type_bonus[i]


    def_down_mult = 1.0 + kit["enemy_def_down"]
    n_runs = int(runs)
    alive_classes = int(np.sum(tr > 0))
    tgs = _normalize_3(tg_level)
    cav_tg, arc_tg = tgs[1], tgs[2]

    totals = np.zeros(n_runs, dtype=float)
    class_accum = np.zeros(3, dtype=float)

    for run_idx in range(n_runs):
        np.random.seed(1000 + run_idx)
        active_timed = {}  # unique_id -> [effect, val, target_class, turns_left]
        run_class_dmg = np.zeros(3, dtype=float)

        for r_num in range(1, 11):
            r_dmg_up = kit["base_dmg_up"] + kit["vs_inf_dmg_up"]
            r_class_dmg = np.copy(kit["class_dmg_up"])
            r_taken_up = kit["base_enemy_taken_up"]
            r_atk_proc = 0.0
            applied_uniques = set()

            # Roll new procs for this round
            for p_idx, p in enumerate(kit["procs"]):
                triggered = False
                if p.get("type") == "periodic_proc":
                    if r_num % max(1, int(p.get("interval", 4))) == 0:
                        req_c = p.get("req_class", None)
                        if req_c is None or tr[int(req_c)] > 0:
                            triggered = True
                else:
                    req_uid = p.get("requires_uid")
                    if req_uid:
                        triggered = (req_uid in applied_uniques)
                    else:
                        base_ch = float(p.get("chance", 0.0))
                        eff_ch = (1.0 - ((1.0 - base_ch) ** alive_classes)) if (p.get("per_troop_type", False) and alive_classes > 0) else base_ch
                        if np.random.random() < eff_ch:
                            triggered = True

                if triggered:
                    dur = int(p.get("duration", 1))
                    eff = p.get("effect")
                    val = float(p.get("val", 0.0))
                    t_cls = p.get("target_class", None)
                    if dur > 1:
                        uid = p.get("unique_id", f"p_{p_idx}")
                        active_timed[uid] = [eff, val, t_cls, dur]
                    else:
                        uid = p.get("unique_id")
                        if uid:
                            if uid in applied_uniques:
                                continue
                            applied_uniques.add(uid)
                        if eff in ("class_dmg", "double_strike") or (eff == "dmg" and t_cls is not None):
                            r_class_dmg[int(t_cls if t_cls is not None else 0)] += val
                        elif eff == "dmg":
                            r_dmg_up += val
                        elif eff == "enemy_taken_up":
                            r_taken_up += val
                        elif eff == "atk":
                            r_atk_proc += val

            # Apply and decrement active multi-turn procs
            expired = []
            for uid, item in active_timed.items():
                eff, val, t_cls, rem = item
                if eff in ("class_dmg", "double_strike") or (eff == "dmg" and t_cls is not None):
                    r_class_dmg[int(t_cls if t_cls is not None else 0)] += val
                elif eff == "dmg":
                    r_dmg_up += val
                elif eff == "enemy_taken_up":
                    r_taken_up += val
                elif eff == "atk":
                    r_atk_proc += val
                item[3] = rem - 1
                if item[3] <= 0:
                    expired.append(uid)
            for uid in expired:
                del active_timed[uid]

            # Calculate round damage per class
            for i in range(3):
                if tr[i] <= 0:
                    continue
                troop_skill_mult = 1.0
                if i == 1 and cav_tg >= 3:
                    lance_ch = 0.15 if cav_tg >= 5 else 0.10
                    if np.random.random() < lance_ch:
                        troop_skill_mult *= 2.0
                elif i == 2:
                    if np.random.random() < 0.10:
                        troop_skill_mult *= 2.0
                    if arc_tg >= 3:
                        wind_ch = 0.25 if arc_tg >= 5 else 0.15
                        if np.random.random() < wind_ch:
                            troop_skill_mult *= (1.75 if arc_tg >= 8 else 1.50)

                base_spec_atk_i = 1.0 + kit["special_atk"] + kit["class_atk_mod"][i]
                atk_proc_mult = (base_spec_atk_i + r_atk_proc) / base_spec_atk_i
                mult = (1.0 + r_dmg_up + r_class_dmg[i]) * (1.0 + r_taken_up) * def_down_mult * atk_proc_mult * troop_skill_mult

                run_class_dmg[i] += base_round_dmg[i] * mult


        totals[run_idx] = math.ceil(float(np.sum(run_class_dmg)))
        class_accum += run_class_dmg

    valora_mult = 1.0 + (float(valora_pct) / 100.0)
    totals *= valora_mult
    class_accum *= valora_mult

    return {
        "avg_damage": float(np.mean(totals)),
        "p10": float(np.percentile(totals, 10)),
        "p90": float(np.percentile(totals, 90)),
        "class_avg": class_accum / float(n_runs),
    }
