import streamlit as st

from model.predict import predict_salary
from model.preprocess import CATEGORIES, NUMERIC_RANGES

st.set_page_config(page_title="Salary Prediction", page_icon="💼")
st.title("💼 Salary Prediction")
st.write("Enter the job details to estimate the salary.")


def select(label, name):
    return st.selectbox(label, CATEGORIES[name], index=None, placeholder="Choose...")


def number(label, name):
    low, high = NUMERIC_RANGES[name]
    return st.number_input(
        f"{label} ({low}-{high})", min_value=low, max_value=high, value=None, step=1
    )


with st.form("salary_form"):
    left, right = st.columns(2)
    with left:
        job_title = select("Job title", "job_title")
        education_level = select("Education level", "education_level")
        industry = select("Industry", "industry")
        company_size = select("Company size", "company_size")
        location = select("Location", "location")
    with right:
        remote_work = select("Remote work", "remote_work")
        experience_years = number("Years of experience", "experience_years")
        skills_count = number("Number of skills", "skills_count")
        certifications = number("Certifications", "certifications")
    submitted = st.form_submit_button("Predict salary")

if submitted:
    data = {
        "job_title": job_title,
        "experience_years": experience_years,
        "education_level": education_level,
        "skills_count": skills_count,
        "industry": industry,
        "company_size": company_size,
        "location": location,
        "remote_work": remote_work,
        "certifications": certifications,
    }
    try:
        salary = predict_salary(data)
    except ValueError as error:
        st.error(str(error).replace("\n", "\n\n"))
    except FileNotFoundError as error:
        st.error(str(error))
    else:
        st.success(f"Estimated salary: {salary:,.0f}")
