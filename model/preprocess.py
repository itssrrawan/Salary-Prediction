"""Input validation and DataFrame building.

Scaling and encoding are NOT done here: they are already inside the
Pipeline saved in best_model.pkl. Doing them again would break predictions.
"""
import numbers

import pandas as pd


FEATURE_COLUMNS = [
    "job_title", "experience_years", "education_level", "skills_count",
    "industry", "company_size", "location", "remote_work", "certifications",
]


NUMERIC_RANGES = {
    "experience_years": (0, 20),
    "skills_count": (1, 19),
    "certifications": (0, 5),
}

CATEGORIES = {
    "job_title": [
        "AI Engineer", "Backend Developer", "Business Analyst", "Cloud Engineer",
        "Cybersecurity Analyst", "Data Analyst", "Data Scientist", "DevOps Engineer",
        "Frontend Developer", "Machine Learning Engineer", "Product Manager",
        "Software Engineer",
    ],
    "education_level": ["High School", "Diploma", "Bachelor", "Master", "PhD"],
    "industry": [
        "Consulting", "Education", "Finance", "Government", "Healthcare",
        "Manufacturing", "Media", "Retail", "Technology", "Telecom",
    ],
    "company_size": ["Startup", "Small", "Medium", "Large", "Enterprise"],
    "location": [
        "Australia", "Canada", "Germany", "India", "Netherlands", "Remote",
        "Singapore", "Sweden", "UK", "USA",
    ],
    "remote_work": ["Yes", "No", "Hybrid"],
}


def validate_input(data: dict) -> dict:
    """Return a cleaned copy of the input, or raise ValueError listing all errors."""
    if not isinstance(data, dict):
        raise ValueError("Input must be a dictionary.")

    errors, clean = [], {}

    extra = [str(key) for key in data if key not in FEATURE_COLUMNS]
    if extra:
        errors.append(f"Unknown fields: {', '.join(extra)}")

    for name, (low, high) in NUMERIC_RANGES.items():
        value = data.get(name)
        if value is None:
            errors.append(f"{name} is required.")
        elif isinstance(value, bool) or not isinstance(value, numbers.Real):
            errors.append(f"{name} must be a number.")
        elif not low <= value <= high:  # also rejects NaN and infinity
            errors.append(f"{name} must be between {low} and {high}.")
        elif value != int(value):
            errors.append(f"{name} must be a whole number.")
        else:
            clean[name] = int(value)

    for name, allowed in CATEGORIES.items():
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{name} is required.")
            continue
        match = {a.casefold(): a for a in allowed}.get(value.strip().casefold())
        if match is None:
            errors.append(f"{name} must be one of: {', '.join(allowed)}")
        else:
            clean[name] = match

    if errors:
        raise ValueError("\n".join(errors))
    return clean


def preprocess_input(data: dict) -> pd.DataFrame:
    """Validate and return a one-row DataFrame ready for the pipeline."""
    return pd.DataFrame([validate_input(data)], columns=FEATURE_COLUMNS)
