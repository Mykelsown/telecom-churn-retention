"""Generate synthetic Client.csv / Record.csv with the client's schema.

The real files are confidential. This produces the same columns with plausible values,
and makes churn depend on handset age, usage decline and care calls so the models have
a signal to find. Numbers produced from it are NOT the project's results.

    python scripts/make_synthetic_data.py --rows 20000 --out data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLIENT_COLUMNS = (
    "uniqsubs,actvsubs,new_cell,crclscod,asl_flag,totcalls,totmou,totrev,adjrev,adjmou,adjqty,avgrev,avgmou,"
    "avgqty,avg3mou,avg3qty,avg3rev,avg6mou,avg6qty,avg6rev,prizm_social_one,area,dualband,refurb_new,hnd_price,"
    "phones,models,hnd_webcap,truck,rv,ownrent,lor,dwlltype,marital,adults,infobase,income,numbcars,HHstatin,"
    "dwllsize,forgntvl,ethnic,kid0_2,kid3_5,kid6_10,kid11_15,kid16_17,creditcd,eqpdays,Customer_ID"
).split(",")

RECORD_COLUMNS = (
    "rev_Mean,mou_Mean,totmrc_Mean,da_Mean,ovrmou_Mean,ovrrev_Mean,vceovr_Mean,datovr_Mean,roam_Mean,change_mou,"
    "change_rev,drop_vce_Mean,drop_dat_Mean,blck_vce_Mean,blck_dat_Mean,unan_vce_Mean,unan_dat_Mean,plcd_vce_Mean,"
    "plcd_dat_Mean,recv_vce_Mean,recv_sms_Mean,comp_vce_Mean,comp_dat_Mean,custcare_Mean,ccrndmou_Mean,cc_mou_Mean,"
    "inonemin_Mean,threeway_Mean,mou_cvce_Mean,mou_cdat_Mean,mou_rvce_Mean,owylis_vce_Mean,mouowylisv_Mean,"
    "iwylis_vce_Mean,mouiwylisv_Mean,peak_vce_Mean,peak_dat_Mean,mou_peav_Mean,mou_pead_Mean,opk_vce_Mean,"
    "opk_dat_Mean,mou_opkv_Mean,mou_opkd_Mean,drop_blk_Mean,attempt_Mean,complete_Mean,callfwdv_Mean,"
    "callwait_Mean,churn,months,Customer_ID"
).split(",")

CATEGORICAL = {
    "new_cell": ["U", "N", "Y"], "crclscod": ["A", "AA", "B", "C", "EA", "Z"], "asl_flag": ["N", "Y"],
    "prizm_social_one": ["S", "U", "T", "C", "R"], "area": ["CHICAGO AREA", "GREAT LAKES AREA", "NEW YORK CITY AREA",
    "NORTHWEST/ROCKY MOUNTAIN AREA", "SOUTH FLORIDA AREA"], "dualband": ["Y", "N", "T"], "refurb_new": ["N", "R"],
    "hnd_webcap": ["WCMB", "WC", "UNKW"], "ownrent": ["O", "R"], "dwlltype": ["S", "M"], "marital": ["S", "M", "U", "B", "A"],
    "infobase": ["M", "N"], "HHstatin": ["C", "I", "A", "B", "H"], "dwllsize": ["A", "B", "C", "J"],
    "ethnic": ["N", "H", "S", "U", "G", "Z"], "creditcd": ["Y", "N"],
    **{k: ["U", "Y"] for k in ["kid0_2", "kid3_5", "kid6_10", "kid11_15", "kid16_17"]},
}


def make(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = np.arange(1_000_001, 1_000_001 + n)
    mou = rng.gamma(1.5, 340, n)
    rev = 20 + mou * 0.06 + rng.gamma(2, 8, n)
    avg6mou = mou * rng.uniform(0.8, 1.2, n)
    avg3mou = avg6mou * rng.lognormal(0, 0.3, n)
    eqpdays = rng.integers(-5, 1800, n)
    custcare = rng.poisson(1.5, n).astype(float)
    attempt = rng.gamma(2, 60, n)

    client = pd.DataFrame(index=range(n))
    for c in CLIENT_COLUMNS:
        if c in CATEGORICAL:
            client[c] = rng.choice(CATEGORICAL[c], n)
        else:
            client[c] = rng.gamma(2, 50, n).round(2)
    client["Customer_ID"] = ids
    client["eqpdays"] = eqpdays
    client["avg3mou"], client["avg6mou"] = avg3mou.round(0), avg6mou.round(0)
    client["avg3rev"], client["avg6rev"] = rev.round(0), (rev * rng.uniform(0.85, 1.15, n)).round(0)
    client["hnd_price"] = np.where(rng.random(n) < 0.01, np.nan, rng.choice([10, 30, 60, 100, 150, 200], n) - 0.01)

    record = pd.DataFrame(index=range(n))
    for c in RECORD_COLUMNS:
        record[c] = rng.gamma(1.5, 10, n).round(3)
    record["Customer_ID"] = ids
    record["rev_Mean"], record["mou_Mean"] = rev.round(4), mou.round(2)
    record["change_mou"] = (avg3mou - avg6mou).round(2)
    record["custcare_Mean"] = custcare
    record["attempt_Mean"] = attempt.round(3)
    record["drop_blk_Mean"] = (attempt * rng.beta(1.5, 20, n)).round(3)
    record["months"] = rng.integers(6, 61, n)

    logit = (0.0012 * (eqpdays - 400) - 0.0015 * record["change_mou"].clip(-600, 600)
             + 0.08 * custcare - 0.01 * (record["months"] - 18) + rng.normal(0, 1.0, n))
    record["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return client[CLIENT_COLUMNS], record[RECORD_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    client, record = make(args.rows, np.random.default_rng(args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    client.to_csv(args.out / "Client.csv", index=False)
    record.to_csv(args.out / "Record.csv", index=False)
    print(f"wrote {args.rows} synthetic customers to {args.out}/ (churn rate {record['churn'].mean():.3f})")


if __name__ == "__main__":
    main()
