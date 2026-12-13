import json
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "rules.json"


def load_rules() -> list[dict]:
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def check_condition(facts: dict, cond: dict) -> bool:
    fact_name = cond["fact"]
    op = cond["op"]
    target = cond["val"]

    if fact_name not in facts:
        return False

    actual = facts[fact_name]
    if isinstance(actual, list):
        if op == "==":
            return target in actual
        if op == "!=":
            return target not in actual
        return False

    if op == "==":
        return actual == target
    if op == "!=":
        return actual != target
    if op == ">=":
        return actual >= target
    if op == "<=":
        return actual <= target
    if op == "in":
        return actual in target
    return False


def run_forward_chaining(user_inputs: dict, ml_prediction: str, ml_confidence: float) -> dict:
    rules = load_rules()

    cf_evidence = {
        "cf_hp": {0: 0.2, 1: 0.4, 2: 0.75, 3: 1.0}[user_inputs["durasi_hp_idx"]],
        "cf_konsentrasi": (user_inputs["sulit_konsentrasi"] - 1) / 4.0,
        "cf_jadwal_buruk": (5 - user_inputs["jadwal_jelas"]) / 4.0,
        "cf_absen": {0: 0.0, 1: 0.3, 2: 0.7, 3: 1.0}[user_inputs["absensi_idx"]],
        "cf_ml": round(ml_confidence, 4),
    }

    facts = {
        **user_inputs,
        "produktivitas": ml_prediction,
        "masalah": [],
    }
    derived_cf = {}
    fired_rules = []
    recommendations = {}

    for stage in [1, 2]:
        for rule in [r for r in rules if r["stage"] == stage]:
            if all(check_condition(facts, c) for c in rule["conditions"]):
                conc_fact = rule["conclusion"]["fact"]
                conc_val = rule["conclusion"]["val"]

                if rule["cf_source"] == "inherited":
                    parent_masalah = next(
                        (c["val"] for c in rule["conditions"] if c["fact"] == "masalah"), None
                    )
                    cf_user = derived_cf.get(parent_masalah, 0.8)
                else:
                    cf_user = cf_evidence[rule["cf_source"]]

                cf_rule = round(cf_user * rule["cf_pakar"], 4)

                if conc_fact == "masalah":
                    if conc_val not in facts["masalah"]:
                        facts["masalah"].append(conc_val)
                    derived_cf[conc_val] = cf_rule
                elif conc_fact == "strategi":
                    if conc_val in recommendations:
                        old_cf = recommendations[conc_val]
                        recommendations[conc_val] = round(old_cf + cf_rule * (1 - old_cf), 4)
                    else:
                        recommendations[conc_val] = cf_rule

                fired_rules.append({
                    "id": rule["id"],
                    "stage": stage,
                    "description": rule["description"],
                    "cf_user": round(cf_user, 3),
                    "cf_pakar": rule["cf_pakar"],
                    "cf_hasil": cf_rule,
                })

    if not recommendations:
        fallback_strat = "Evaluasi Target Mingguan & Jaga Konsistensi Jam Belajar Mandiri 2-3 Jam/Hari"
        recommendations[fallback_strat] = round(0.75 * ml_confidence, 4)

    sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return {
        "masalah_terdeteksi": facts["masalah"],
        "fired_rules": fired_rules,
        "recommendations": sorted_recs,
    }