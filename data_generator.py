import os
import random
from datetime import datetime, timedelta
import pandas as pd


DISTRICTS = {
    "Bhopal": {"lat": 23.2599, "lon": 77.4126, "wards": ["Ward 12 - Kolar", "Ward 45 - Arera", "Ward 28 - Bairagarh", "Ward 62 - Govindpura"]},
    "Indore": {"lat": 22.7196, "lon": 75.8577, "wards": ["Ward 18 - Vijay Nagar", "Ward 31 - Palasia", "Ward 54 - Rau", "Ward 09 - Rajwada"]},
    "Jabalpur": {"lat": 23.1815, "lon": 79.9864, "wards": ["Ward 14 - Civil Lines", "Ward 22 - Adhartal", "Ward 39 - Garha", "Ward 07 - Wright Town"]},
    "Gwalior": {"lat": 26.2183, "lon": 78.1828, "wards": ["Ward 11 - Lashkar", "Ward 29 - Morar", "Ward 42 - Thatipur", "Ward 05 - City Centre"]},
    "Ujjain": {"lat": 23.1765, "lon": 75.7885, "wards": ["Ward 08 - Freeganj", "Ward 19 - Mahakal Area", "Ward 33 - Nanakheda", "Ward 41 - Rishi Nagar"]},
}

# Recurring root-cause scenarios across MP line departments
SCENARIOS = [
    {
        "department": "Public Health Engineering (PHE)",
        "category": "Water Supply Disruption",
        "true_root_cause": "Aging Distribution Pipeline Leakage & Low Overhead Tank Pressure",
        "district_bias": "Bhopal",
        "ward_bias": "Ward 12 - Kolar",
        "spike_recent": True,
        "templates": [
            "Ward mein pichle 5 din se nal mein ganda aur kam pressure ka paani aa raha hai, pipeline toot gayi hai.",
            "No drinking water supply for 4 days in our lane, main feeder valve leaks every morning.",
            "पानी की सप्लाई बहुत कम प्रेशर से आ रही है और पाइपलाइन से गंदा पानी मिल रहा है, कृपया सुधार करें।",
            "Repeat complaint: water tanker also did not arrive after closing previous 181 ticket, pipe leakage still unfixed.",
            "Subah 10 minute ke liye mitti wala paani aata hai, complaint close kar di bina fix kiye. Call me on 9826012345.",
        ],
    },
    {
        "department": "MPMKVVCL / Energy Department",
        "category": "Frequent Power Outage & Voltage Fluctuation",
        "true_root_cause": "Overloaded 11kV Feeder & Unbalanced Distribution Transformer",
        "district_bias": "Indore",
        "ward_bias": "Ward 18 - Vijay Nagar",
        "spike_recent": True,
        "templates": [
            "Roz raat ko 3-4 baar transformer trip ho jata hai aur voltage bahut low rehta hai.",
            "Frequent unscheduled power cuts every evening between 7 PM and 10 PM due to overloaded feeder.",
            "हमारे क्षेत्र में ट्रांसफार्मर बार-बार फॉल्ट हो रहा है, बिजली 6 घंटे से बंद है।",
            "Ticket closed saying fuse replaced, but same feeder tripped again within 12 hours. Contact 9425098765.",
            "Low voltage ki wajah se motor aur appliances kharab ho rahe hain, transformer upgrade ki zarurat hai.",
        ],
    },
    {
        "department": "Food & Civil Supplies",
        "category": "PDS Ration Distribution Failure",
        "true_root_cause": "e-POS Biometric Authentication Failure & Delayed Monthly Stock Sync",
        "district_bias": "Gwalior",
        "ward_bias": "Ward 29 - Morar",
        "spike_recent": True,
        "templates": [
            "Ration dukan par e-POS machine mein fingerprint match nahi ho raha, 3 baar chakkar laga chuke hain.",
            "Fair price shop dealer says monthly wheat stock not synced on portal, families sent back empty-handed.",
            "राशन की दुकान पर बायोमेट्रिक मशीन काम नहीं कर रही है और पूरा राशन नहीं मिल पा रहा। आधार 4521 8890 1234।",
            "Reopened grievance: ration quota still pending despite officer marking resolved last week.",
            "PDS shop khulne ka koi fix time nahi hai aur POS server down bol kar wapas bhej dete hain.",
        ],
    },
    {
        "department": "Urban Administration & Development",
        "category": "Solid Waste & Drainage Blockage",
        "true_root_cause": "Missed Door-to-Door Waste Collection Route & Pre-Monsoon Drain Siltation",
        "district_bias": "Ujjain",
        "ward_bias": "Ward 08 - Freeganj",
        "spike_recent": False,
        "templates": [
            "Kachra gaadi 1 hafte se gali mein nahi aayi hai, nali jam hone se ganda paani road par beh raha hai.",
            "Open drain completely choked with silt and plastic; foul smell and mosquito breeding near school.",
            "सफाई कर्मचारी नियमित नहीं आ रहे हैं, नाली जाम है और कचरे का ढेर लगा हुआ है।",
            "Previous complaint was closed with photo of another street, our drain blockage is still untouched.",
            "Door-to-door garbage van skips our lane daily, garbage piling up near main chowk.",
        ],
    },
    {
        "department": "Public Works Department (PWD)",
        "category": "Road Damage & Waterlogging",
        "true_root_cause": "Poor Sub-Base Patchwork & Uncoordinated Utility Trench Cutting",
        "district_bias": "Jabalpur",
        "ward_bias": "Ward 22 - Adhartal",
        "spike_recent": False,
        "templates": [
            "Cable bichhane ke baad road khod kar chhod di, bade gaddhe ho gaye hain aur roz accidents ho rahe hain.",
            "Severe potholes and waterlogging on main arterial road; temporary patch washed away in two days.",
            "सड़क पर गहरे गड्ढे हो गए हैं, पाइपलाइन के लिए खुदाई के बाद मरम्मत नहीं की गई।",
            "Third repeat complaint on 181: patchwork lasts barely a week because drainage slope is broken.",
            "Main road par gaddhe aur kichad ki wajah se ambulance aur school bus nikalna mushkil hai. Email: ramesh.mp@gmail.com",
        ],
    },
    {
        "department": "Revenue Department",
        "category": "Land Record & Mutation Delay",
        "true_root_cause": "Pending Patwari Verification & Missing Khasra Digitization Sync",
        "district_bias": "Bhopal",
        "ward_bias": "Ward 28 - Bairagarh",
        "spike_recent": False,
        "templates": [
            "Namantaran (mutation) application 90 din se pending hai, patwari verification report upload nahi hui.",
            "Khasra correction applied online 2 months ago, portal still shows pending at tehsil level.",
            "भूमि नामांतरण और खसरा सुधार का आवेदन कई महीनों से लंबित है, कोई अपडेट नहीं मिल रहा।",
            "Complaint closed without solving khasra map mismatch, forced to file repeat grievance.",
            "Tehsil office mein file aage nahi badh rahi, online status hamesha under process dikhata hai.",
        ],
    },
]


def generate_dataset(num_records: int = 240, output_path: str = "data/mp_grievances.csv") -> pd.DataFrame:
    random.seed(42)
    now = datetime.now()
    rows = []

    for i in range(1, num_records + 1):
        scenario = random.choice(SCENARIOS)

        # 70% chance complaint comes from the hotspot district/ward to create realistic clusters
        if random.random() < 0.70:
            district = scenario["district_bias"]
            ward = scenario["ward_bias"] if random.random() < 0.65 else random.choice(DISTRICTS[district]["wards"])
        else:
            district = random.choice(list(DISTRICTS.keys()))
            ward = random.choice(DISTRICTS[district]["wards"])

        # Create realistic recent surge for spike_recent scenarios
        if scenario["spike_recent"] and random.random() < 0.62:
            days_ago = random.randint(0, 6)
        else:
            days_ago = random.randint(0, 29)

        timestamp = now - timedelta(days=days_ago, hours=random.randint(0, 23), minutes=random.randint(0, 59))

        base_lat = DISTRICTS[district]["lat"]
        base_lon = DISTRICTS[district]["lon"]
        lat = round(base_lat + random.uniform(-0.045, 0.045), 5)
        lon = round(base_lon + random.uniform(-0.045, 0.045), 5)

        text = random.choice(scenario["templates"])

        # Repeat/reopen indicators (higher for hotspot clusters)
        is_hotspot = district == scenario["district_bias"]
        if is_hotspot and random.random() < 0.58:
            reopen_count = random.choices([1, 2, 3], weights=[50, 35, 15])[0]
            is_repeat = True
        elif random.random() < 0.22:
            reopen_count = 1
            is_repeat = True
        else:
            reopen_count = 0
            is_repeat = False

        status = random.choices(
            ["Open", "In Progress", "Reopened", "Closed - Unsatisfied", "Closed - Resolved"],
            weights=[22, 20, 24 if is_repeat else 6, 18 if is_repeat else 8, 16 if is_repeat else 44],
        )[0]

        resolution_days = random.randint(2, 28) if "Closed" in status else random.randint(1, 18)
        sla_days = 7 if scenario["department"] in ["Public Health Engineering (PHE)", "MPMKVVCL / Energy Department"] else 15
        sla_breached = resolution_days > sla_days

        rows.append(
            {
                "ticket_id": f"MP181-2026-{10000 + i}",
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "district": district,
                "ward": ward,
                "lat": lat,
                "lon": lon,
                "department": scenario["department"],
                "category": scenario["category"],
                "raw_text": text,
                "status": status,
                "reopen_count": reopen_count,
                "is_repeat": is_repeat,
                "resolution_days": resolution_days,
                "sla_days": sla_days,
                "sla_breached": sla_breached,
                "ground_truth_root_cause": scenario["true_root_cause"],
            }
        )

    df = pd.DataFrame(rows).sort_values("timestamp", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"Dataset generated successfully: {len(df)} records saved to data/mp_grievances.csv")
    print(df[["ticket_id", "district", "department", "is_repeat", "status"]].head())
