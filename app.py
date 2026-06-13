
import streamlit as st
import pandas as pd
import joblib

# ======================
# Page Config
# ======================
st.set_page_config(
    page_title="Campus Placement Predictor",
    page_icon="🎓",
    layout="wide"
)

# ======================
# Load Model
# ======================
model = joblib.load(
    "model_campus_placement.pkl"
)

# ======================
# Title
# ======================
st.markdown(
    """
    <h1 style='text-align:center;'>
        🎓 Campus Placement Predictor
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <h4 style='text-align:center; color:gray;'>
        Predict whether a student will be placed based on academic performance and profile
    </h4>
    """,
    unsafe_allow_html=True
)

st.divider()

# ======================
# Sidebar Inputs
# ======================
st.sidebar.header(
    "📌 Enter Student Details"
)

# Gender
gender = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)

# Secondary School
secondary_school_percentage = st.sidebar.slider(
    "Secondary School Percentage (10th Grade)",
    0.0, 100.0, 70.0
)

secondary_school_board = st.sidebar.selectbox(
    "Secondary School Board",
    ["Central", "Others"]
)

# Higher Secondary School
higher_secondary_percentage = st.sidebar.slider(
    "Higher Secondary School Percentage (12th Grade)",
    0.0, 100.0, 70.0
)

higher_secondary_board = st.sidebar.selectbox(
    "Higher Secondary School Board",
    ["Central", "Others"]
)

higher_secondary_stream = st.sidebar.selectbox(
    "Higher Secondary Stream",
    ["Arts", "Commerce", "Science"]
)

# Degree
degree_percentage = st.sidebar.slider(
    "Undergraduate Degree Percentage",
    0.0, 100.0, 60.0
)

degree_type = st.sidebar.selectbox(
    "Degree Type",
    [
        "Others",
        "Commerce & Management",
        "Science & Technology"
    ]
)

# Work Experience
work_experience = st.sidebar.selectbox(
    "Prior Work Experience",
    ["No", "Yes"]
)

# Employability Test
employability_test_percentage = st.sidebar.slider(
    "Employability Test Percentage",
    0.0, 100.0, 60.0
)

# MBA
mba_specialization = st.sidebar.selectbox(
    "MBA Specialization",
    [
        "Marketing & Finance",
        "Marketing & HR"
    ]
)

mba_percentage = st.sidebar.slider(
    "MBA Percentage",
    0.0, 100.0, 60.0
)

# ======================
# Encoding
# ======================
gender = 1 if gender == "Male" else 0

secondary_school_board = (
    1 if secondary_school_board == "Central"
    else 0
)

higher_secondary_board = (
    1 if higher_secondary_board == "Central"
    else 0
)

work_experience = (
    1 if work_experience == "Yes"
    else 0
)

mba_specialization = (
    1 if mba_specialization
    == "Marketing & HR"
    else 0
)

higher_secondary_stream_map = {
    "Arts": 0,
    "Commerce": 1,
    "Science": 2
}

degree_type_map = {
    "Others": 0,
    "Commerce & Management": 1,
    "Science & Technology": 2
}

higher_secondary_stream = (
    higher_secondary_stream_map[
        higher_secondary_stream
    ]
)

degree_type = degree_type_map[
    degree_type
]

# ======================
# Predict Button
# ======================
predict = st.button(
    "🚀 Predict Placement",
    use_container_width=True
)

st.divider()

# ======================
# Prediction
# ======================
if predict:

    input_df = pd.DataFrame({
        'gender': [gender],
        'ssc_p': [
            secondary_school_percentage
        ],
        'ssc_b': [
            secondary_school_board
        ],
        'hsc_p': [
            higher_secondary_percentage
        ],
        'hsc_b': [
            higher_secondary_board
        ],
        'hsc_s': [
            higher_secondary_stream
        ],
        'degree_p': [
            degree_percentage
        ],
        'degree_t': [
            degree_type
        ],
        'workex': [
            work_experience
        ],
        'etest_p': [
            employability_test_percentage
        ],
        'specialisation': [
            mba_specialization
        ],
        'mba_p': [
            mba_percentage
        ]
    })

    prediction = model.predict(
        input_df
    )[0]

    probability = (
        model.predict_proba(
            input_df
        )[0][1]
    )

    st.subheader(
        "📊 Prediction Result"
    )

    st.progress(
        int(probability * 100)
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Placement Probability",
            f"{probability*100:.2f}%"
        )

    with col2:
        st.metric(
            "Confidence",
            f"{max(probability, 1-probability)*100:.2f}%"
        )

    if prediction == 1:

        st.success(
            "🎉 Congratulations! "
            "You are likely to be PLACED."
        )

        st.balloons()

    else:

        st.error(
            "❌ Placement chances are low."
        )

        st.info(
            "Focus on academics, aptitude tests, "
            "projects, and communication skills."
        )

else:

    st.info(
        "👈 Fill in the details from the sidebar "
        "and click Predict Placement."
    )

