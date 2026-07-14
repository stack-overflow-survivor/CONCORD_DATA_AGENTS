"""
Generates SYNTHETIC "legacy mainframe" claims data: garbled column names,
inconsistent formats, mixed sentinel values for missing data, and no
documentation -- exactly the "garbage data trapped in archaic, multi-decade
database architectures" described in the project brief.

Run once to (re)produce data/legacy_claims_raw.csv. No real patient,
member, or claims data is used or referenced -- names, IDs, and diagnosis
codes are all randomly generated placeholders.
"""
import csv
import os
import random

random.seed(42)

FIRST_NAMES = ["James", "Maria", "Wei", "Fatima", "Carlos", "Aisha", "Liam", "Sofia", "Noah", "Priya",
               "Ethan", "Chen", "Olivia", "Mateo", "Grace", "Daniel", "Amara", "Lucas", "Nina", "Omar"]
LAST_NAMES = ["Nguyen", "Smith", "Garcia", "Khan", "Johnson", "Kim", "Rossi", "Silva", "Brown", "Patel",
              "Müller", "Kowalski", "Osei", "Tanaka", "Novak", "Alvarez", "Haddad", "Petrov", "Costa", "Reid"]

GENDER_VARIANTS = ["M", "F", "1", "2", "Male", "Female", "m", "f", "", "UNK"]
STATUS_VARIANTS = ["A", "I", "ACTIVE", "INACTV", "term'd", "Active", "TERM", "", "9"]
REGION_VARIANTS = ["NE", "North East", "ne ", "SW", "South-West", "MW", "midwest", "SE", " se", "West", "W"]
DIAG_CODES = ["E11.9", "I10", "J45.909", "M54.5", "K21.9", "F41.1", "N39.0", "R51", "Z00.00", "BADCODE", "", "9999"]

DATE_FORMATS = [
    lambda d: d.strftime("%Y-%m-%d"),
    lambda d: d.strftime("%m/%d/%Y"),
    lambda d: d.strftime("%d-%b-%y").upper(),
    lambda d: d.strftime("%Y%m%d"),
]

MISSING_SENTINELS = ["", "NULL", "N/A", "-999", "UNK", "9999-99-99"]


def random_date(start_year, end_year):
    import datetime
    year = random.randint(start_year, end_year)
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    return datetime.date(year, month, day)


def maybe_missing(value, p=0.06):
    return random.choice(MISSING_SENTINELS) if random.random() < p else value


def make_row(i):
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    name_format = random.choice(["last_first", "first_last", "upper", "lower"])
    if name_format == "last_first":
        name = f"{last.upper()}, {first.upper()}"
    elif name_format == "first_last":
        name = f"{first} {last}"
    elif name_format == "upper":
        name = f"{first.upper()} {last.upper()}"
    else:
        name = f"{first.lower()} {last.lower()}"

    dob = random_date(1945, 2015)
    dob_str = random.choice(DATE_FORMATS)(dob)
    dob_str = maybe_missing(dob_str, p=0.04)

    claim_date = random_date(2022, 2026)
    claim_date_str = random.choice(DATE_FORMATS)(claim_date)

    amount = round(random.uniform(25, 8500), 2)
    amount_format = random.choice(["plain", "dollar", "comma", "sentinel"])
    if amount_format == "plain":
        amount_str = f"{amount}"
    elif amount_format == "dollar":
        amount_str = f"${amount:,.2f}"
    elif amount_format == "comma":
        amount_str = f"{amount:,.2f}"
    else:
        amount_str = random.choice(["-999", "N/A", ""])

    pt_id = f"MBR{str(100000 + i)}"
    if random.random() < 0.05:
        pt_id = " " + pt_id.lower() + "  "

    row = {
        "PT_ID": pt_id,
        "PT_NM": name,
        "DOB_TXT": dob_str,
        "GNDR_CD": random.choice(GENDER_VARIANTS),
        "PLCY_ST": random.choice(STATUS_VARIANTS),
        "CLM_AMT_STR": amount_str,
        "CLM_DT": claim_date_str,
        "DIAG_CD": random.choice(DIAG_CODES),
        "PROV_NM": f"DR. {random.choice(LAST_NAMES).upper()}",
        "REGION_CD": random.choice(REGION_VARIANTS),
    }
    return row


def main():
    n_rows = 250
    rows = [make_row(i) for i in range(n_rows)]

    # sprinkle in some exact duplicate rows -- another classic legacy-data issue
    for _ in range(8):
        rows.append(random.choice(rows[:n_rows]).copy())

    random.shuffle(rows)

    out_path = os.path.join(os.path.dirname(__file__), "data", "legacy_claims_raw.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} synthetic legacy claims rows to {out_path}")


if __name__ == "__main__":
    main()
