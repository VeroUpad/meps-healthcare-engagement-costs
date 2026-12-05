# -*- coding: utf-8 -*-
"""
Predicting the Price of Health Dashboard

HOW TO RUN
    conda activate [env]                #replace [env] with any environment with pandas, numpy and plotly
    pip install -r requirements.txt     #installs streamlit + scikit-learn 1.9
    streamlit run streamlit_app.py      #run this from the repo folder

WHERE TO CHANGE THINGS  (search for the numbered banners, ex: "[1] VARIABLE")
    [0] CONFIG: file paths, colors, chart template, default values
    [1] VARIABLE: labels and predictor blocks for columns
    [2] DATA LOADING: reading the CSV and building grouped columns
    [3] STATISTICS: group summaries, confidence intervals, correlations
    [4] CHARTS: one function per Plotly figure
    [5] PAGE: header + sidebar filters
    [6] PAGE: KPI metric row
    [7] PAGE: spending-at-a-glance charts (shown in the Project Overview tab)
    [8] PAGE: tabs (Project Overview, Variable Explorer, Predictive Models, Strongest Associations,
        Variable Interactions, Conditions, Look Up a Profile)
    [9] PAGE: footer expanders


"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

st.set_page_config(
    page_title="MEPS - Healthcare Spending Drivers",
    page_icon=":hospital:",
    layout="wide",
)


pio.templates.default = "none"

#[0]CONFIG
APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "meps_health_expenditures_v1.csv"  
LOGO_PATH = APP_DIR / "images" / "logo.png" 
MODEL_PATH = APP_DIR / "models" / "no_bills_models.joblib"  

#Key columns
OUTCOME = "tot_exp_y2"  #total 2024 healthcare spending ($)
OUTCOME_LOG = "log_tot_exp_y2"  #log(1 + tot_exp_y2)
HIGH_COST = "high_cost_y2"  #1 = top 20% of 2024 spenders
PRIOR_SPEND = "tot_exp_y1"  #total 2023 spending ($)
ID_COL = "dupersid"
NOT_PREDICTORS = {OUTCOME, OUTCOME_LOG, HIGH_COST, ID_COL}

#Statistics settings
N_BOOT = 400  #bootstrap resamples for mean/median CIs (more = smoother but slower)
RANDOM_SEED = 42  
DEFAULT_MIN_N = 30  #groups with fewer adults are hidden from charts (sidebar slider)

DEFAULT_EXPLORER = ("conditions", "n_chronic")  #(block, variable) in the explorer tab
DEFAULT_HEATMAP = ("age", "insurance")  #(rows, columns) in the two-variable tab
DEFAULT_TOP_N = 20  #bars in the "strongest associations" chart
DEFAULT_HIGHLIGHT = "prior_use"  #block highlighted in that chart ("" = none)

#sidebar filters: (column, label). Add any categorical column from the registry.
SIDEBAR_FILTERS = [
    ("sex", "Sex"),
    ("race_eth", "Race / Ethnicity"),
    ("insurance", "Insurance Coverage (2023)"),
    ("poverty_cat", "Family Income (2023)"),
    ("region", "Census Region"),
    ("tot_exp_y1", "Total Spending in 2023"),
]

#fields in the "find similar adults" form (tab[8]): (column, label).
PROFILE_FIELDS = [
    ("age", "Age"),
    ("sex", "Sex"),
    ("insurance", "Insurance Coverage (2023)"),
    ("n_chronic", "Self-Reported Chronic Conditions"),
    ("tot_exp_y1", "Total Spending in 2023"),
    ("self_rated_health", "Self-Rated Health (2023)"),
]

STATS = {
    "mean": {"label": "Average (Mean) 2024 Spending", "short": "Mean $", "unit": "$"},
    "median": {"label": "Typical (Median) 2024 Spending", "short": "Median $", "unit": "$"},
    "pct_high": {"label": "% High-Cost (Top 20% in 2024)", "short": "% High-Cost", "unit": "%"},
    "pct_zero": {"label": "% Who Spent $0 in 2024", "short": "% Spent $0", "unit": "%"},
}

#spending bands (lower bound included, upper bound excluded)-
SPEND_EDGES = [0, 1, 500, 2_000, 5_000, 10_000, 25_000, 50_000, np.inf]
SPEND_LABELS = ["$0", "$1–499", "$500–1,999", "$2,000–4,999", "$5,000–9,999",
                "$10,000–24,999", "$25,000–49,999", "$50,000+"]
SPEND_LABELS_SHORT = ["$0", "$1–499", "$500–2K", "$2K–5K", "$5K–10K", "$10K–25K",
                      "$25K–50K", "$50K+"]

FONT_FAMILY = '"Source Sans", "Source Sans Pro", sans-serif'  #Streamlit's font
COLORS = {
    "light": {
        "paper": "#FFFFFF",  #chart background outside the plot area
        "plot": "#EAEAF2",  #plot area
        "grid": "#FFFFFF",  
        "font": "#242424",
        "surface": "#EAEAF2",  #used for thin gaps between touching marks
        "primary": "#264653",  #for single-series bars/lines
        "secondary": "#7A9E9F",  #2023 values, "all adults"
        "higher": "#E34948",  #group clearly ABOVE the overall value 
        "lower": "#2A78D6",  #group clearly BELOW the overall value
        "neutral": "#A3A3A3",  #not clearly different from overall
        "muted": "#B7BDC7",  #blocks that are not highlighted
        "ink": "#262730",  #reference lines/error bars/annotations
        "band_ramp": ["#72A8B6", "#56909F", "#3D7886", "#2B616D", "#224750"],  
        "heat_scale": [[0.0, "#D5E5E8"], [1.0, "#224750"]],  
        "table_header": "#D5E5E8",  
        "table_header_text": "#262730",
        "table_cell": "#F0F2F6",
        "table_text": "#262730",
        "tint_higher": "#F8D7D6",
        "tint_lower": "#D6E5F7",
        "tint_small": "#DCDCE0",
        "tint_match": "#D5E5E8",  #highlighted row (your persona) in the persona table
    },
    "dark": {
        "paper": "rgba(0,0,0,0)",  
        "plot": "#211F1C",
        "grid": "#3A3732",
        "font": "#EDEBE8",
        "surface": "#211F1C",
        "primary": "#6FB0C0",
        "secondary": "#3D7886",
        "higher": "#E66767",
        "lower": "#3987E5",
        "neutral": "#B0B0B0",
        "muted": "#55524C",
        "ink": "#E6E6E6",
        "band_ramp": ["#285E6A", "#357685", "#4B92A2", "#6FB0C0", "#97CFDD"],
        "heat_scale": [[0.0, "#16303A"], [1.0, "#97CFDD"]],
        "table_header": "#264653",
        "table_header_text": "#FFFFFF",
        "table_cell": "#2D2B27",
        "table_text": "#FFFFFF",
        "tint_higher": "#5A2A2C",
        "tint_lower": "#22385A",
        "tint_small": "#3A3732",
        "tint_match": "#1F4450",
    },
}

MISSING = "Missing"  #label for missing / not-asked values (shown as its own group)
HIGHER, SIMILAR, LOWER, TOO_FEW = (
    "Higher than overall", "Not clearly different", "Lower than overall", "Too few adults")

#Personas: keys are the names saved in the model file ("mobility_impared" keeps the notebook's
#spelling)
PERSONAS = {
    "generally_healthy": ("Generally Healthy", "🌿",
                          "Below average diagnoses and limitations on all 21 answers."),
    "cardiometabolic": ("Cardiometabolic", "🩸",
                        "High cholesterol, high blood pressure and diabetes, each about 2× as "
                        "common as average."),
    "mobility_impared": ("Mobility-Impaired", "🦯",
                         "Trouble walking plus social and other limitations, 4–6× as common as "
                         "average."),
    "heart_diseased": ("Heart Disease", "🫀",
                       "Angina, heart attack and coronary heart disease, 13–23× as common as "
                       "average."),
    "lung_diseased": ("Lung Disease", "🫁",
                      "Emphysema (54×) and chronic bronchitis (9×) far more common than average."),
    "needs_daily_living_help": ("Needs Daily-Living Help", "🤝",
                                "Help with personal care (29×) and everyday tasks (22×); cognitive "
                                "limits are also common (10×)."),
}

#21 Health Profile questions (13 diagnoses, 2 self-ratings, 6 limitations)
PROFILE_DIAGNOSES = {  #"Has a doctor ever told you that you have..."
    "dx_hibp": "High blood pressure", "dx_chol": "High cholesterol", "dx_diabetes": "Diabetes",
    "dx_chd": "Coronary heart disease", "dx_angina": "Angina", "dx_mi": "Heart attack",
    "dx_oth_heart": "Other heart disease", "dx_stroke": "Stroke", "dx_emphysema": "Emphysema",
    "dx_bronchitis": "Chronic bronchitis (past 12 months)", "dx_asthma": "Asthma",
    "dx_cancer": "Cancer", "dx_arthritis": "Arthritis",
}
PROFILE_RATINGS = {"self_rated_health": "Physical health", "self_rated_mental": "Mental health"}
PROFILE_LIMITS = {  #"Because of your health, do you..."
    "adl_help": "Need help with personal care (bathing, dressing, eating)",
    "iadl_help": "Need help with everyday tasks (phone, bills, medicines, meals, shopping)",
    "walk_limit": "Have trouble walking, climbing stairs, lifting, bending or standing",
    "cog_limit": "Have memory loss or confusion, or trouble making decisions",
    "social_limit": "Feel limited in social or recreational activities",
    "any_limitation": "Feel limited at work, school or housework, or have trouble seeing or hearing",
}
#short names used when describing what makes each persona distinctive (persona table)
PROFILE_SHORT = {
    "dx_hibp": "high blood pressure", "dx_chol": "high cholesterol", "dx_diabetes": "diabetes",
    "dx_chd": "coronary heart disease", "dx_angina": "angina", "dx_mi": "heart attack",
    "dx_oth_heart": "other heart disease", "dx_stroke": "stroke", "dx_emphysema": "emphysema",
    "dx_bronchitis": "chronic bronchitis", "dx_asthma": "asthma", "dx_cancer": "cancer",
    "dx_arthritis": "arthritis", "self_rated_health": "poorer physical health",
    "self_rated_mental": "poorer mental health", "adl_help": "personal-care help",
    "iadl_help": "everyday-task help", "walk_limit": "trouble walking",
    "cog_limit": "cognitive limits", "social_limit": "social limits",
    "any_limitation": "any limitation",
}

#The 11 cost questions
COST_QUESTIONS = {
    "age": ("Age", "Age"),
    "sex": ("Sex", "Sex"),
    "region": ("Census region", "Region"),
    "insurance": ("Health insurance in the past year", "Insurance"),
    "education": ("Highest degree", "Education"),
    "poverty_pct": ("Family income as a % of the federal poverty line", "Income"),
    "n_conditions": ("Number of different health conditions you had in the past year",
                     "Number of conditions"),
    "dx_diabetes": ("Has a doctor ever told you that you have diabetes?", "Diabetes"),
    "any_limitation": ("Are you limited in daily activities, walking, work or housework, or "
                       "seeing or hearing?", "Any limitation"),
    "routine_checkup": ("Did you make a check-up or routine-care appointment in the past 12 "
                        "months?", "Routine checkup"),
    "has_usual_source": ("Is there a doctor's office or clinic you usually go to when sick?",
                         "Usual source of care"),
}

#Held-out test R² (1,416 adults; R² of log spending)
#(label shown in the chart, test R², model name shown on hover). 
#The accuracy chart shows each R² as the % of spending differences explained. 
MODEL_TEST_R2 = [
    ("Last year's spending only (for comparison)", 0.441, "linear regression using only 2023 spending"),
    ("All 123 predictors", 0.485, "ridge regression"),
    ("All 123 predictors, tree model", 0.501, "gradient boosting"),
    ("11 questions (your estimate)", 0.474, "ridge regression"),
    ("11 questions, tree model", 0.483, "gradient boosting"),
    ("11 questions, 40 most similar adults", 0.452, "k-nearest neighbors"),
]
ACCURACY_BASELINE = "All 123 predictors"

#Model leaderboard (Predictive Models tab): every model scored once on the same 1,416 held-out adults.
#Test R² of log spending, copied from notebook outputs.
#(group, label, test R², method shown on hover, source)
WITH_BILLS, NO_BILLS, BASELINE = ("With Last Year's Bills", "Without Any Bills", "Simple Rules")
MODEL_RESULTS = [
    (BASELINE, "Guess the average for everyone", 0.000, "mean-only baseline", "veronica_v1 cell 29"),
    (BASELINE, "Next year = last year", 0.365, "2023 spending used as the 2024 guess",
     "kenzie_v1 cell 73"),
    (BASELINE, "Last year's spending only", 0.441, "linear regression on 2023 spending",
     "kenzie_v1 cell 73"),
    (WITH_BILLS, "All 137 predictors, lasso", 0.531, "lasso regression (alpha = 0.01)",
     "kenzie_v1 cell 73"),
    (WITH_BILLS, "All 137 predictors, gradient boosting", 0.539, "gradient boosting (trees)",
     "kenzie_v1 cell 73"),
    (NO_BILLS, "All 123 predictors, ridge", 0.485, "ridge regression", "veronica_v1 cell 29"),
    (NO_BILLS, "All 123 predictors, gradient boosting", 0.501, "gradient boosting (trees)",
     "veronica_v1 cell 29"),
    (NO_BILLS, "Health persona + 23 background questions", 0.407,
     "ridge regression with the K-means persona label", "veronica_v1 cell 29"),
    (NO_BILLS, "11 questions, 40 most similar adults", 0.452, "k-nearest neighbors (k = 40)",
     "veronica_v1, Nov 30 version (commit c167fe9)"),
    (NO_BILLS, "11 questions, gradient boosting", 0.483, "gradient boosting (trees), race-blind",
     "veronica_v1 cell 29"),
    (NO_BILLS, "11 questions, ridge", 0.474, "ridge regression, race-blind",
     "veronica_v1 cell 29"),
]
EXPERIMENT_LOG = [
    ("Kenzie", None, 0.531, 0.531, None),
    ("Kenzie", None, 0.539, 0.539, None),
]

APP_MODEL = "11 questions, ridge"

CLASSIFIER_LOG = [
    ("Last year's top 20% (simple rule)", None, 0.731, 0.594, "Baseline", 0.528),
    ("Logistic regression on 2023 spending", 0.823, 0.812, 0.792, "Baseline", 0.378),
    ("Logistic regression, no penalty", 0.835, None, None, "Overfit rare yes/no flags", None),
    ("Ridge logistic regression", 0.846, None, None, "Close second", None),
    ("Lasso logistic regression", 0.848, 0.847, 0.799, "Kept: best on the test set", 0.431),
    ("K-nearest neighbors (k = 401)", 0.834, None, None, "Under-predicted risk", None),
    ("Gradient boosting classifier", 0.855, 0.839, 0.739, "Best in CV, behind lasso on test",
     0.445),
]
BEST_CLASSIFIER = "Lasso logistic regression"
SIMPLE_RULE = "Last year's top 20% (simple rule)"

BLOCK_SHARES = {"prior_use": 42.2, "demographics": 18.1, "conditions": 16.6, "engagement": 13.4,
                "health_status": 5.6, "behavior": 4.1}
BLOCK_ALONE = {"prior_use": 0.497, "demographics": 0.283, "conditions": 0.306, "engagement": 0.259,
               "health_status": 0.125, "behavior": 0.103}


SILHOUETTE = {2: 0.442, 3: 0.398, 4: 0.364, 5: 0.249, 6: 0.265, 7: 0.277, 8: 0.290, 9: 0.232,
              10: 0.258}
K_SENSITIVITY = {4: 0.403, 5: 0.407, 6: 0.407, 7: 0.409, 8: 0.411}
N_PERSONAS = 6
RACE_AWARE_CV, RACE_BLIND_CV = 0.481, 0.476  #11-question ridge CV R² with / without race 
N_TRAIN, N_TEST = 5_663, 1_416
BEST_DOLLAR_R2 = 0.282  #best model (gradient boosting, all 137) R² in plain dollars 

#[1] Variables: one entry per predictor column
#label: short name (for dashboard)           
#block: predictor block (BLOCKS)
#meps: original MEPS variable 
#desc: one-line definition (from the codebook)
#kind: how values become groups
#binary: 0/1 for No/Yes
#coded: small integer codes that represent labels (ex: 1 = Excellent, 5 = Poor)
#category: text values are labels in the order listed
#binned: numbers cut into ranges [edge_i, edge_i+1) with bin_labels
#log: True = use log(1 + x) when correlating (skewed 2023 dollars & counts)

BLOCKS = {
    "demographics": {"label": "Demographics", "short": "Demographics"},
    "prior_use": {"label": "Prior spending & use (2023)", "short": "Prior use"},
    "conditions": {"label": "Diagnosed conditions", "short": "Conditions"},
    "health_status": {"label": "Health status", "short": "Health status"},
    "engagement": {"label": "Healthcare engagement", "short": "Engagement"},
    "behavior": {"label": "Behavior & attitudes", "short": "Behavior"},
    "other": {"label": "Other (auto-detected columns)", "short": "Other"},
}

def binary(label, block, meps, desc):
    return {"label": label, "block": block, "meps": meps, "desc": desc,
            "kind": "binary", "codes": {0: "No", 1: "Yes"}}

def coded(label, block, meps, desc, codes):
    return {"label": label, "block": block, "meps": meps, "desc": desc,
            "kind": "coded", "codes": codes}

def category(label, block, meps, desc, levels):
    return {"label": label, "block": block, "meps": meps, "desc": desc,
            "kind": "category", "levels": levels}

def binned(label, block, meps, desc, edges, bin_labels, log=False):
    return {"label": label, "block": block, "meps": meps, "desc": desc,
            "kind": "binned", "edges": edges, "bin_labels": bin_labels, "log": log}

INF = np.inf
HEALTH_5 = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
AGREE_5 = {"DISAGREE STRONGLY": "Disagree strongly", "DISAGREE SOMEWHAT": "Disagree somewhat",
           "UNCERTAIN": "Uncertain", "AGREE SOMEWHAT": "Agree somewhat",
           "AGREE STRONGLY": "Agree strongly"}

VARIABLES = {
    #A. Demographics
    "age": binned("Age", "demographics", "AGEY1X",
                  "Age as of 12/31/2023 (MEPS top-codes age at 85).",
                  [18, 30, 40, 50, 60, 70, 80, INF],
                  ["18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–85"]),
    "sex": category("Sex", "demographics", "SEX", "Sex.",
                    {"FEMALE": "Female", "MALE": "Male"}),
    "race_eth": category("Race / ethnicity", "demographics", "RACETHX",
                         "Race/ethnicity (edited/imputed).",
                         {"HISPANIC": "Hispanic",
                          "NON-HISPANIC WHITE ONLY": "Non-Hispanic White",
                          "NON-HISPANIC BLACK ONLY": "Non-Hispanic Black",
                          "NON-HISPANIC ASIAN ONLY": "Non-Hispanic Asian",
                          "NON-HISPANIC OTHER RACE OR MULTIPLE RACE": "Non-Hispanic Other/Multiple Races"}),
    "marital": category("Marital status", "demographics", "MARRYY1X",
                        "Marital status as of 12/31/2023.",
                        {"MARRIED": "Married", "NEVER MARRIED": "Never Married",
                         "DIVORCED": "Divorced", "SEPARATED": "Separated", "WIDOWED": "Widowed"}),
    "education": category("Highest degree", "demographics", "HIDEG",
                          "Highest degree when the person first entered MEPS.",
                          {"NO DEGREE": "No degree", "GED": "GED",
                           "HIGH SCHOOL DIPLOMA": "High School Diploma",
                           "BACHELOR'S DEGREE": "Bachelor's Degree",
                           "MASTER'S DEGREE": "Master's Degree",
                           "DOCTORATE DEGREE": "Doctorate", "OTHER DEGREE": "Other Degree"}),
    "region": category("Census region", "demographics", "REGIONY1",
                       "Census region as of 12/31/2023.",
                       {"NORTHEAST": "Northeast", "MIDWEST": "Midwest", "SOUTH": "South",
                        "WEST": "West"}),
    "employment": category("Employment (Round 2)", "demographics", "EMPST2H",
                           "Employment status at the Round 2 interview (2023). MEPS merges "
                           "'not employed' with 'employed earlier in the round only'.",
                           {"EMPLOYED AT RD 2 INT DATE": "Employed",
                            "JOB TO RETURN TO AT RD 2 INT DATE": "Job to return to",
                            "NOT EMPL AT INT DATE/NOT EMPL DUR RD 2": "Not Employed"}),
    "poverty_cat": category("Family income (% of poverty line)", "demographics", "POVCATY1",
                            "2023 family income as a percent of the federal poverty line.",
                            {"POOR/NEGATIVE": "Poor (<100%)", "NEAR POOR": "Near Poor (100–124%)",
                             "LOW INCOME": "Low Income (125–199%)",
                             "MIDDLE INCOME": "Middle Income (200–399%)",
                             "HIGH INCOME": "High Income (400%+)"}),
    "poverty_pct": binned("Family income, % of poverty line (continuous)", "demographics",
                          "POVLEVY1", "2023 family income as a percent of the poverty line.",
                          [0, 100, 200, 300, 400, 600, INF],
                          ["<100%", "100–199%", "200–299%", "300–399%", "400–599%", "600%+"]),
    "insurance": category("Insurance coverage (2023)", "demographics", "INSCOVY1",
                          "Any private coverage at any time in 2023 / public only / "
                          "uninsured all year.",
                          {"ANY PRIVATE": "Any Private", "PUBLIC ONLY": "Public Only",
                           "UNINSURED": "Uninsured"}),
    "medicaid": binary("Had Medicaid/CHIP in 2023", "demographics", "MCDEVY1",
                       "Covered by Medicaid or CHIP at any time in 2023."),
    "medicare": binary("Had Medicare in 2023", "demographics", "MCREVY1",
                       "Covered by Medicare at any time in 2023."),
    "uninsured_all_year": binary("Uninsured all of 2023", "demographics", "UNINSY1",
                                 "No health insurance at any time in 2023."),

    #B. Prior spending & use (2023)
    "tot_exp_y1": binned("Total spending, 2023", "prior_use", "TOTEXPY1",
                         "Total 2023 health care expenditures, all payers.",
                         SPEND_EDGES, SPEND_LABELS, log=True),
    "ob_exp_y1": binned("Office-based spending, 2023", "prior_use", "OBVEXPY1",
                        "2023 spending on office-based provider visits.",
                        [0, 1, 500, 2_000, 5_000, INF],
                        ["$0", "$1–499", "$500–1,999", "$2,000–4,999", "$5,000+"], log=True),
    "er_exp_y1": binned("ER spending, 2023", "prior_use", "ERTEXPY1",
                        "2023 emergency room facility + doctor spending.",
                        [0, 1, 1_000, 5_000, INF], ["$0", "$1–999", "$1,000–4,999", "$5,000+"],
                        log=True),
    "ip_exp_y1": binned("Inpatient hospital spending, 2023", "prior_use", "IPTEXPY1",
                        "2023 hospital inpatient facility + doctor spending.",
                        [0, 1, 10_000, 30_000, INF],
                        ["$0", "$1–9,999", "$10,000–29,999", "$30,000+"], log=True),
    "rx_exp_y1": binned("Prescription drug spending, 2023", "prior_use", "RXEXPY1",
                        "2023 spending on prescription medicines.",
                        [0, 1, 100, 1_000, 5_000, INF],
                        ["$0", "$1–99", "$100–999", "$1,000–4,999", "$5,000+"], log=True),
    "hh_exp_y1": binned("Home health spending, 2023", "prior_use", "HHAEXPY1",
                        "2023 home health agency spending.",
                        [0, 1, 5_000, INF], ["$0", "$1–4,999", "$5,000+"], log=True),
    "oop_exp_y1": binned("Out-of-pocket spending, 2023", "prior_use", "TOTSLFY1",
                         "2023 amount paid by self/family.",
                         [0, 1, 250, 1_000, 3_000, INF],
                         ["$0", "$1–249", "$250–999", "$1,000–2,999", "$3,000+"], log=True),
    "ob_visits_y1": binned("Office-based visits, 2023", "prior_use", "OBTOTVY1",
                           "Number of office-based provider visits in 2023.",
                           [0, 1, 3, 6, 12, 25, INF], ["0", "1–2", "3–5", "6–11", "12–24", "25+"],
                           log=True),
    "op_visits_y1": binned("Hospital outpatient visits, 2023", "prior_use", "OPTOTVY1",
                           "Number of hospital outpatient department visits in 2023.",
                           [0, 1, 2, 5, INF], ["0", "1", "2–4", "5+"], log=True),
    "er_visits_y1": binned("ER visits, 2023", "prior_use", "ERTOTY1",
                           "Number of emergency room visits in 2023.",
                           [0, 1, 2, INF], ["0", "1", "2+"], log=True),
    "ip_discharges_y1": binned("Hospital stays, 2023", "prior_use", "IPDISY1",
                               "Number of hospital discharges in 2023.",
                               [0, 1, 2, INF], ["0", "1", "2+"], log=True),
    "ip_nights_y1": binned("Nights in hospital, 2023", "prior_use", "IPNGTDY1",
                           "Nights in the hospital for 2023 discharges.",
                           [0, 1, 4, 10, INF], ["0", "1–3", "4–9", "10+"], log=True),
    "rx_fills_y1": binned("Prescription fills, 2023", "prior_use", "RXTOTY1",
                          "Prescribed medicines including refills, 2023.",
                          [0, 1, 5, 12, 24, 48, INF], ["0", "1–4", "5–11", "12–23", "24–47", "48+"],
                          log=True),
    "hh_days_y1": binned("Home health days, 2023", "prior_use", "HHTOTDY1",
                         "Days with home health provider care in 2023.",
                         [0, 1, 30, INF], ["0", "1–29", "30+"], log=True),

    #C. Diagnosed conditions
    "dx_hibp": binary("Ever diagnosed: high blood pressure", "conditions", "HIBPDXY1",
                      "Ever told they have high blood pressure (not pregnancy-only), reported in 2023."),
    "dx_chd": binary("Ever diagnosed: coronary heart disease", "conditions", "CHDDXY1",
                     "Ever told they have coronary heart disease, reported in 2023."),
    "dx_angina": binary("Ever diagnosed: angina", "conditions", "ANGIDXY1",
                        "Ever told they have angina, reported in 2023."),
    "dx_mi": binary("Ever diagnosed: heart attack", "conditions", "MIDXY1",
                    "Ever told they had a heart attack (MI), reported in 2023."),
    "dx_oth_heart": binary("Ever diagnosed: other heart disease", "conditions", "OHRTDXY1",
                           "Ever told they have another kind of heart disease, reported in 2023."),
    "dx_stroke": binary("Ever diagnosed: stroke", "conditions", "STRKDXY1",
                        "Ever told they had a stroke or TIA (mini-stroke), reported in 2023."),
    "dx_emphysema": binary("Ever diagnosed: emphysema", "conditions", "EMPHDXY1",
                           "Ever told they have emphysema, reported in 2023."),
    "dx_bronchitis": binary("Chronic bronchitis (last 12 months)", "conditions", "CHBRON1",
                            "Had chronic bronchitis in the last 12 months (Round 1, 2023)."),
    "dx_chol": binary("Ever diagnosed: high cholesterol", "conditions", "CHOLDXY1",
                      "Ever told they have high cholesterol, reported in 2023."),
    "dx_cancer": binary("Ever diagnosed: cancer", "conditions", "CANCERY1",
                        "Ever told they have cancer or a malignancy of any kind, reported in 2023."),
    "dx_diabetes": binary("Ever diagnosed: diabetes", "conditions", "DIABDXY1_M18",
                          "Ever told they have diabetes (not gestational), reported in 2023."),
    "dx_arthritis": binary("Ever diagnosed: arthritis", "conditions", "ARTHDXY1",
                           "Ever told they have arthritis, reported in 2023."),
    "dx_asthma": binary("Ever diagnosed: asthma", "conditions", "ASTHDXY1",
                        "Ever told they have asthma, reported in 2023."),
    "n_chronic": binned("Number of self-reported chronic conditions", "conditions", "(derived)",
                        "How many of the 13 self-reported diagnoses above are 'yes' ",
                        [0, 1, 2, 3, 4, 5, INF], ["0", "1", "2", "3", "4", "5+"]),
    "n_conditions": binned("Number of conditions in the 2023 conditions file", "conditions",
                           "(derived, HC-249)",
                           "Distinct conditions recorded for the person in the 2023 Medical "
                           "Conditions file. Mostly recorded when a condition comes up at a "
                           "medical visit, so it partly reflects 2023 care use.",
                           [0, 1, 3, 6, 10, INF], ["0", "1–2", "3–5", "6–9", "10+"]),

    #D. Health status
    "self_rated_health": coded("Self-rated health", "health_status", "RTHLTH2",
                               "Perceived health status (Round 2, 2023), 1 = excellent ... 5 = poor.",
                               HEALTH_5),
    "self_rated_mental": coded("Self-rated mental health", "health_status", "MNHLTH2",
                               "Perceived mental health status (Round 2, 2023), 1 = excellent ... "
                               "5 = poor.", HEALTH_5),
    "any_limitation": binary("Any limitation", "health_status", "ANYLMIY1",
                             "Any ADL/IADL help, walking, activity, vision or hearing limitation "
                             "(Rounds 1-2, 2023)."),
    "adl_help": binary("Needs help with personal care (ADL)", "health_status", "ADLHLP1",
                       "Receives help or supervision with activities of daily living (Round 1)."),
    "iadl_help": binary("Needs help with everyday tasks (IADL)", "health_status", "IADLHP1",
                        "Receives help with using the phone, paying bills, medications, meals, "
                        "laundry or shopping (Round 1)."),
    "walk_limit": binary("Physical limitation", "health_status", "WLKLIM1",
                         "Difficulty walking, climbing stairs, grasping, reaching, lifting, "
                         "bending or standing (Round 1)."),
    "cog_limit": binary("Cognitive limitation", "health_status", "COGLIM1",
                        "Confusion/memory loss, trouble making decisions, or needs supervision "
                        "for safety (Round 1)."),
    "social_limit": binary("Social limitation", "health_status", "SOCLIM1",
                           "Limited in social or recreational activities (Round 1)."),
    "physical_score": binned("Physical health score (VR-12 PCS)", "health_status", "VPCS2",
                             "VR-12 physical component summary from the self-administered "
                             "questionnaire (SAQ); SF-12v2 metric, 50 = U.S. average, higher = "
                             "better.",
                             [0, 30, 40, 50, 60, INF], ["<30", "30–39", "40–49", "50–59", "60+"]),
    "mental_score": binned("Mental health score (VR-12 MCS)", "health_status", "VMCS2",
                           "VR-12 mental component summary (SAQ); SF-12v2 metric, 50 = U.S. "
                           "average, higher = better.",
                           [0, 30, 40, 50, 60, INF], ["<30", "30–39", "40–49", "50–59", "60+"]),
    "k6_distress": binned("Psychological distress (K6)", "health_status", "K6SUM2",
                          "Kessler K6 score for the past 30 days (SAQ), 0-24; 13+ = serious "
                          "psychological distress.",
                          [0, 5, 13, INF], ["0–4 (low)", "5–12 (moderate)", "13–24 (serious)"]),
    "phq2_depress": binned("Depression screen (PHQ-2)", "health_status", "PHQ22",
                           "PHQ-2 score for the past 2 weeks (SAQ), 0-6; 3+ = positive screen.",
                           [0, 1, 3, INF], ["0", "1–2", "3–6 (positive screen)"]),

    #E. Healthcare engagement
    "has_usual_source": binary("Has a usual source of care", "engagement", "HAVEUS2",
                               "Has a particular doctor's office, clinic or other place they "
                               "usually go when sick (Round 2)."),
    "routine_checkup": binary("Made a routine check-up appointment", "engagement", "ADRTCR2",
                              "Made an appointment for a check-up or routine care in the last "
                              "12 months (SAQ)."),
    "office_visits_saq": coded("Doctor's office visits, last 12 months (SAQ)", "engagement",
                               "ADAPPT2",
                               "Visits to a doctor's office or clinic in the last 12 months, "
                               "not counting ER visits (SAQ).",
                               {0: "None", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5–9", 6: "10+"}),
    "needed_specialist": binary("Made a specialist appointment", "engagement", "ADSPCL2",
                                "Made any appointment to see a specialist in the last 12 months "
                                "(SAQ). MEPS labels this 'needed to see specialist'."),
    "care_rating": binned("Rating of all health care (0–10)", "engagement", "ADHECR2",
                          "Rating of all health care in the last 12 months, 0 = worst ... "
                          "10 = best (SAQ). Asked only of adults with 1+ office visits, so "
                          "'Missing' includes people with no visits.",
                          [0, 7, 9, INF], ["0–6", "7–8", "9–10"]),
    "delayed_care_cost": binary("Delayed medical care due to cost", "engagement", "DLAYCA2",
                                "Delayed medical care because of worry about cost (past 12 months)."),
    "unafford_care": binary("Could not afford needed care", "engagement", "AFRDCA2",
                            "Needed medical care but could not afford it (past 12 months)."),
    "delayed_rx_cost": binary("Delayed prescriptions due to cost", "engagement", "DLAYPM2",
                              "Delayed getting prescription medicines because of cost "
                              "(past 12 months)."),
    "unafford_rx": binary("Could not afford prescriptions", "engagement", "AFRDPM2",
                          "Needed prescription medicines but could not afford them "
                          "(past 12 months)."),
    "covid_vax_ever": binary("Ever had a COVID-19 vaccine", "engagement", "COVAXEVR1",
                             "Ever received a COVID-19 vaccine (Round 1, 2023)."),

    #F. Behavior & attitudes
    "smoker": binary("Currently smokes", "behavior", "ADSMOK2", "Currently smokes (SAQ)."),
    "no_need_insurance": category("\"Healthy enough to not need insurance\"", "behavior",
                                  "ADINSA2",
                                  "Agreement with: \"I'm healthy enough that I really don't need "
                                  "health insurance.\" (SAQ)", AGREE_5),
    "risk_taker": category("\"Can overcome illness without medical help\"", "behavior",
                           "ADOVER2",
                           "Agreement with: \"I can overcome illness without help from a "
                           "medically trained person.\" (SAQ) Stored in our CSV as `risk_taker`.",
                           AGREE_5),
}

#Conditions-file columns (built from the 2023 Medical Conditions file)
#Body-system counts: n_cond_<system> = number of conditions recorded in that system.
BODY_SYSTEMS = {
    "blood": "Blood & Immune", "circulatory": "Circulatory", "congenital": "Congenital",
    "dental": "Dental", "digestive": "Digestive", "ear": "Ear",
    "endocrine": "Endocrine & Metabolic", "external_cause": "External Causes", "eye": "Eye",
    "genitourinary": "Genitourinary", "health_factors": "Health-Status Factors",
    "infectious": "Infectious", "injury": "Injury & Infections",
    "mental_behavioral": "Mental & Behavioral", "musculoskeletal": "Musculoskeletal",
    "neoplasm": "Neoplasms", "nervous": "Nervous System",
    "perinatal": "Perinatal", "pregnancy": "Pregnancy-Related", "respiratory": "Respiratory",
    "skin": "Skin", "symptoms": "Symptoms & Abnormal Findings",
}
for _key, _name in BODY_SYSTEMS.items():
    VARIABLES[f"n_cond_{_key}"] = binned(
        f"Conditions recorded: {_name.lower()}", "conditions", "(derived, HC-249)",
        f"Number of 2023 conditions-file records in the {_name.lower()} body system.",
        [0, 1, 2, INF], ["0", "1", "2+"])

#CCSR category flags (1 = person has a 2023 condition in this category)
CCSR_DESCRIPTIONS = {
    "CIR000": "Rare circulatory condition (masked by MEPS)",
    "CIR007": "Essential hypertension",
    "CIR011": "Coronary atherosclerosis and other heart disease",
    "CIR017": "Cardiac dysrhythmias",
    "DEN001": "Any dental condition including traumatic injury",
    "DEN002": "Nontraumatic dental conditions",
    "DIG004": "Esophageal disorders",
    "DIG025": "Other specified and unspecified gastrointestinal disorders",
    "EAR001": "Otitis media",
    "END001": "Thyroid disorders",
    "END002": "Diabetes mellitus without complication",
    "END005": "Diabetes mellitus, Type 2",
    "END007": "Nutritional deficiencies",
    "END010": "Disorders of lipid metabolism",
    "EYE002": "Cataract and other lens disorders",
    "FAC000": "Rare health-status/contact factor (masked by MEPS)",
    "FAC012": "Other specified encounters and counseling",
    "FAC014": "Medical examination/evaluation",
    "FAC025": "Other specified status",
    "GEN004": "Urinary tract infections",
    "INF003": "Bacterial infections",
    "INF008": "Viral infection",
    "INF012": "COVID-19",
    "INJ000": "Rare injury or poisoning (masked by MEPS)",
    "INJ031": "Allergic reactions",
    "INJ064": "Other unspecified injuries, subsequent encounter",
    "MBD002": "Depressive disorders",
    "MBD005": "Anxiety and fear-related disorders",
    "MBD007": "Trauma- and stressor-related disorders",
    "MBD014": "Neurodevelopmental disorders",
    "MUS000": "Rare musculoskeletal condition (masked by MEPS)",
    "MUS006": "Osteoarthritis",
    "MUS010": "Musculoskeletal pain, not low back pain",
    "MUS011": "Spondylopathies/spondyloarthropathy (including infective)",
    "MUS025": "Other specified connective tissue disease",
    "MUS038": "Low back pain",
    "NVS010": "Headache; including migraine",
    "NVS016": "Sleep wake disorders",
    "RSP001": "Sinusitis",
    "RSP006": "Other specified upper respiratory infections",
    "RSP007": "Other specified and unspecified upper respiratory disease",
    "RSP009": "Asthma",
    "SKN007": "Other specified and unspecified skin disorders",
    "SYM006": "Abdominal pain and other digestive/abdomen signs and symptoms",
    "SYM010": "Nervous system signs and symptoms",
    "SYM013": "Respiratory signs and symptoms",
    "SYM016": "Other general signs and symptoms",
    "SYM017": "Abnormal findings without diagnosis",
}
for _code, _desc in CCSR_DESCRIPTIONS.items():
    VARIABLES[f"ccsr_{_code}"] = binary(
        f"{_desc} ({_code})", "conditions", f"CCSR {_code} (HC-249)",
        f"Has a 2023 conditions-file record in CCSR category {_code}: {_desc}.")

#[2] Data loading
#Turn one column into an ordered categorical of display groups
def make_groups(values: pd.Series, spec: dict) -> pd.Series: 
    kind = spec["kind"]
    if kind == "binned":
        numbers = pd.to_numeric(values, errors="coerce")
        labels = pd.cut(numbers, bins=spec["edges"], labels=spec["bin_labels"], right=False)
        mapped, order = labels.astype(object), list(spec["bin_labels"])
    elif kind in ("binary", "coded"):
        mapped = pd.to_numeric(values, errors="coerce").map(spec["codes"])
        order = list(spec["codes"].values())
    elif kind == "category":
        mapped = values.map(spec["levels"])
        order = list(spec["levels"].values())
    else:
        raise ValueError(f"Unknown kind {kind!r} for {spec['label']}")
    grouped = pd.Categorical(mapped, categories=order + [MISSING])
    return pd.Series(grouped, index=values.index).fillna(MISSING)

def infer_spec(col: str, values: pd.Series) -> dict: #Registry entry for a column that is not in VARIABLES 
    desc = "Auto-detected column (add it to VARIABLES in streamlit_app.py to label it)."
    if pd.api.types.is_numeric_dtype(values):
        distinct = np.sort(values.dropna().unique())
        if len(distinct) and set(distinct) <= {0, 1}:
            return binary(col, "other", "", desc)
        if len(distinct) <= 8:
            return coded(col, "other", "", desc, {v: f"{v:g}" for v in distinct})
        edges = np.unique(np.nanquantile(values, [0, 0.2, 0.4, 0.6, 0.8]))
        edges = list(edges) + [INF]
        labels = [f"{lo:,.4g}+" if hi == INF else f"{lo:,.4g} to <{hi:,.4g}"
                  for lo, hi in zip(edges[:-1], edges[1:])]
        return binned(col, "other", "", desc + " Grouped into quintiles.", edges, labels)
    top_levels = values.dropna().astype(str).value_counts().index[:12]
    return category(col, "other", "", desc, {v: v.title() for v in top_levels})


def detail_band_labels(cutoff: float) -> list[str]: #five 2024 spending bands
    return ["$0", "$1–999", "$1,000–4,999", f"$5,000–{cutoff - 1:,.0f}",
            f"Top 20% (${cutoff:,.0f}+)"]

@st.cache_data(show_spinner="Loading MEPS data...")
def load_data(path_str: str, file_modified: float) -> dict:
  #Read the CSV and pre-compute everything that does not depend on the filters.
    df = pd.read_csv(path_str)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])  # saved pandas index
    if OUTCOME_LOG not in df:
        df[OUTCOME_LOG] = np.log1p(df[OUTCOME])
    if HIGH_COST not in df:
        df[HIGH_COST] = (df[OUTCOME] >= df[OUTCOME].quantile(0.8)).astype(int)

    #Registry= hand-written entries 
    registry = {col: spec for col, spec in VARIABLES.items() if col in df.columns}
    for col in df.columns:
        if col not in registry and col not in NOT_PREDICTORS and "_y2" not in col:
            registry[col] = infer_spec(col, df[col])
    absent = [col for col in VARIABLES if col not in df.columns]

    groups = pd.DataFrame({col: make_groups(df[col], spec) for col, spec in registry.items()},
                          index=df.index)

    cutoff = float(df.loc[df[HIGH_COST] == 1, OUTCOME].min())  #smallest top-20% bill
    bands = pd.DataFrame({
        "band_2024": pd.cut(df[OUTCOME], SPEND_EDGES, right=False, labels=SPEND_LABELS_SHORT),
        "band_2023": pd.cut(df[PRIOR_SPEND], SPEND_EDGES, right=False, labels=SPEND_LABELS_SHORT),
        "band_detail": pd.cut(df[OUTCOME], [0, 1, 1_000, 5_000, cutoff, INF], right=False,
                              labels=detail_band_labels(cutoff)),
    }, index=df.index)

    #Inputs for the correlation ranking (tab [8]) one numeric column per variable
    #(log1p for skewed 2023 dollars/counts) and one 0/1 column per category level.
    assoc_cols, assoc_meta = {}, []
    for col, spec in registry.items():
        if spec["kind"] == "category":
            known = groups[col] != MISSING
            for level in groups[col].cat.categories:
                if level == MISSING:
                    continue
                item = f"{col}={level}"
                assoc_cols[item] = (groups[col] == level).astype(float).where(known)
                assoc_meta.append({"item": item, "variable": col, "block": spec["block"],
                                   "label": f"{spec['label']}: {level}"})
        else:
            x = pd.to_numeric(df[col], errors="coerce").astype(float)
            if spec.get("log"):
                x = np.log1p(x.clip(lower=0))
            assoc_cols[col] = x
            assoc_meta.append({"item": col, "variable": col, "block": spec["block"],
                               "label": spec["label"]})
    assoc_x = pd.DataFrame(assoc_cols, index=df.index)
    assoc_meta = pd.DataFrame(assoc_meta).set_index("item")
    assoc_meta["is_binary"] = [bool(set(assoc_x[c].dropna().unique()) <= {0.0, 1.0})
                               for c in assoc_x.columns]
    assert list(assoc_meta.index) == list(assoc_x.columns)  #rows of meta = columns of x

    dictionary = pd.DataFrame([{
        "Column": col,
        "Label": spec["label"],
        "Type of Information": BLOCKS[spec["block"]]["label"],
        "MEPS Source": spec.get("meps", ""),
        "Groups used in charts": ", ".join(c for c in groups[col].cat.categories if c != MISSING),
        "% missing": round(float((groups[col] == MISSING).mean() * 100), 1),
        "Description": spec["desc"],
    } for col, spec in registry.items()])

    return {
        "df": df, "groups": groups, "bands": bands, "registry": registry, "absent": absent,
        "cutoff": cutoff, "assoc_x": assoc_x, "assoc_meta": assoc_meta, "dictionary": dictionary,
    }

#[3] statistics measured

def stat_value(y: np.ndarray, high: np.ndarray, stat: str) -> float: #The selected spending measure for one set of adults.
    if len(y) == 0:
        return np.nan
    if stat == "mean":
        return float(np.mean(y))
    if stat == "median":
        return float(np.median(y))
    if stat == "pct_high":
        return float(np.mean(high) * 100)
    if stat == "pct_zero":
        return float(np.mean(y == 0) * 100)
    raise ValueError(stat)

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half

def stat_ci(y: np.ndarray, high: np.ndarray, stat: str, rng: np.random.Generator):
    n = len(y)
    if n < 2:
        return np.nan, np.nan
    if stat in ("pct_high", "pct_zero"):
        hits = int(np.sum(high)) if stat == "pct_high" else int(np.sum(y == 0))
        lo, hi = wilson_interval(hits, n)
        return lo * 100, hi * 100
    samples = y[rng.integers(0, n, size=(N_BOOT, n))]
    estimates = samples.mean(axis=1) if stat == "mean" else np.median(samples, axis=1)
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return float(lo), float(hi)

def group_summary(sel: pd.DataFrame, grp: pd.Series, stat: str, min_n: int,
                  show_missing: bool) -> tuple[pd.DataFrame, float]:
#One row per group of `grp`: size, spending summaries, the chosen statistic + 95% CI.
#compares each group's CI with the value for ALL adults in the selection:
#Assigned HIGHER/LOWER when the whole CI is above / below it, otherwise 'SIMILAR'.
    y = sel[OUTCOME].to_numpy(dtype=float)
    y23 = sel[PRIOR_SPEND].to_numpy(dtype=float)
    high = sel[HIGH_COST].to_numpy(dtype=float)
    overall = stat_value(y, high, stat)
    codes = grp.cat.codes.to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for i, name in enumerate(grp.cat.categories):
        if name == MISSING and not show_missing:
            continue
        m = codes == i
        n = int(m.sum())
        if n == 0:
            continue
        yg, hg = y[m], high[m]
        small = n < min_n
        lo, hi = (np.nan, np.nan) if small else stat_ci(yg, hg, stat, rng)
        flag = TOO_FEW if small else HIGHER if lo > overall else LOWER if hi < overall else SIMILAR
        rows.append({
            "group": name, "n": n, "pct_sel": n / len(y) * 100,
            "mean": yg.mean(), "median": float(np.median(yg)),
            "pct_high": hg.mean() * 100, "pct_zero": float(np.mean(yg == 0) * 100),
            "mean23": float(np.nanmean(y23[m])),
            "value": stat_value(yg, hg, stat), "lo": lo, "hi": hi, "flag": flag, "small": small,
        })
    return pd.DataFrame(rows), overall

def two_way_summary(sel: pd.DataFrame, g_rows: pd.Series, g_cols: pd.Series, stat: str,
                    show_missing: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    #The chosen statistic and the number of adults for every (row group, column group).
    d = pd.DataFrame({"r": g_rows, "c": g_cols, "y": sel[OUTCOME].astype(float),
                      "h": sel[HIGH_COST].astype(float)})
    if not show_missing:
        d = d[(d["r"] != MISSING) & (d["c"] != MISSING)]
    d["zero"] = (d["y"] == 0).astype(float)
    grouped = d.groupby(["r", "c"], observed=True)
    value = {"mean": grouped["y"].mean(), "median": grouped["y"].median(),
             "pct_high": grouped["h"].mean() * 100, "pct_zero": grouped["zero"].mean() * 100}[stat]
    counts = grouped.size()
    rows = [c for c in g_rows.cat.categories if c in set(d["r"])]
    cols = [c for c in g_cols.cat.categories if c in set(d["c"])]
    val = value.unstack("c").reindex(index=rows, columns=cols)
    cnt = counts.unstack("c").reindex(index=rows, columns=cols).fillna(0).astype(int)
    return val, cnt

def condition_summary(sel: pd.DataFrame, items: list[tuple], stat: str,
                      min_n: int) -> pd.DataFrame:
    y = sel[OUTCOME].to_numpy(dtype=float)
    high = sel[HIGH_COST].to_numpy(dtype=float)
    rows = []
    for col, label, x in items:
        has, has_not = x == 1, x == 0
        n_with, n_without = int(has.sum()), int(has_not.sum())
        if n_with == 0 or n_without == 0:
            continue
        v_with = stat_value(y[has], high[has], stat)
        v_without = stat_value(y[has_not], high[has_not], stat)
        rows.append({
            "column": col, "label": label, "n_with": n_with,
            "prevalence": n_with / (n_with + n_without) * 100,
            "value": v_with, "value_without": v_without,
            "ratio": v_with / v_without if v_without > 0 else np.nan,
            "small": n_with < min_n,
        })
    return pd.DataFrame(rows)

def association_table(assoc_x: pd.DataFrame, assoc_meta: pd.DataFrame, log_y: pd.Series,
                      min_n: int) -> pd.DataFrame:
#Pearson r between every predictor (or category level) and log(1 + 2024 spending).
#2023 dollars/counts are log1p-transformed, categories become 0/1 indicators
#each r uses the adults with a non-missing value 
#A 0/1 item needs at least `min_n` adults on each side.
#(associations) shows model-based importance 
    x = assoc_x.to_numpy(dtype=float)
    y = log_y.to_numpy(dtype=float)
    valid = ~np.isnan(x)
    v = valid.astype(float)
    xz = np.where(valid, x, 0.0)
    n = v.sum(axis=0)
    sum_y, sum_yy = v.T @ y, v.T @ (y * y)
    sum_x, sum_xx, sum_xy = xz.sum(axis=0), (xz * xz).sum(axis=0), xz.T @ y
    with np.errstate(invalid="ignore", divide="ignore"):
        var_x = sum_xx - sum_x**2 / n
        var_y = sum_yy - sum_y**2 / n
        r = (sum_xy - sum_x * sum_y / n) / np.sqrt(var_x * var_y)
    is_01 = assoc_meta["is_binary"].to_numpy()
    enough = (n >= min_n) & (~is_01 | ((sum_x >= min_n) & (n - sum_x >= min_n)))
    usable = enough & (var_x > 1e-9 * np.maximum(sum_xx, 1.0)) & (var_y > 0) & np.isfinite(r)
    out = assoc_meta.loc[usable].copy()
    out["r"], out["n"] = r[usable], n[usable].astype(int)
    out["abs_r"] = out["r"].abs()
    return out.sort_values("abs_r", ascending=False)

#[4]Charts

def current_theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except AttributeError:
        return "light"

C = COLORS[current_theme()]  #active palette
st.session_state["drawn_theme"] = current_theme()  

@st.fragment(run_every="2s")
def redraw_on_theme_change() -> None:
    if current_theme() != st.session_state.get("drawn_theme"):
        st.rerun()

redraw_on_theme_change()

def fmt_dollars(x: float) -> str:
    return "–" if pd.isna(x) else f"${x:,.0f}"

def fmt_estimate(x: float) -> str:
    return "under $50" if x < 50 else fmt_dollars(x)

def fmt_pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.1f}%"

def fmt_stat(x: float, stat: str) -> str:
    return fmt_dollars(x) if STATS[stat]["unit"] == "$" else fmt_pct(x)

def hover_value(stat: str, field: str) -> str: 
    if STATS[stat]["unit"] == "$":
        return "$%{" + field + ":,.0f}"
    return "%{" + field + ":.1f}%"

def md_safe(text: str) -> str:
    return text.replace("$", "\\$")

def strength_word(r: float) -> str:
    a = abs(r)
    return "strong" if a >= 0.5 else "moderate" if a >= 0.3 else "weak" if a >= 0.1 else "very weak"

def signed_dollars(x: float) -> str:
    return ("+" if x >= 0 else "-") + f"${abs(x):,.0f}"

def delta_args(diff: float, text: str, tolerance: float, inverse: bool = True) -> dict:
    if pd.isna(diff) or abs(diff) < tolerance:
        return {"delta": text, "delta_color": "off", "delta_arrow": "off"}
    return {"delta": text, "delta_color": "inverse" if inverse else "off"}

def axis_format(stat: str) -> dict:
    if STATS[stat]["unit"] == "$":
        return {"tickprefix": "$", "tickformat": "~s"}  
    return {"ticksuffix": "%", "tickformat": ".0f"}

def base_layout(title: str, subtitle: str = "", height: int | None = None, #Put chart-specific axis settings in `xaxis` / `yaxis`
                legend: bool | int = False, grid: bool = True, xaxis: dict | None = None,
                yaxis: dict | None = None, **extra) -> dict:
    #legend=True for one legend row, or the number of rows it wraps to

    def axis(custom: dict | None) -> dict:
        merged = {"showgrid": grid, "gridcolor": C["grid"], "linecolor": C["grid"],
                  "zerolinecolor": C["grid"], "ticks": "", "automargin": True,
                  "title": {"standoff": 12}}
        custom = dict(custom or {})
        if "title" in custom:  
            merged["title"] = {**merged["title"], **custom.pop("title")}
        merged.update(custom)
        return merged

    title_spec = {"text": title, "x": 0, "xanchor": "left", "y": 0.98, "yanchor": "top",
                  "yref": "container", "font": {"size": 15}}
    top = 40
    if subtitle:
        title_spec["subtitle"] = {"text": subtitle, "font": {"size": 12}}
        top += 20
    if legend:
        top += 35 + 20 * (int(legend) - 1)
    layout = {
        "font": {"family": FONT_FAMILY, "color": C["font"], "size": 12},
        "paper_bgcolor": C["paper"], "plot_bgcolor": C["plot"],
        "title": title_spec,
        "margin": {"l": 0, "r": 25, "b": 10, "t": top},
        "showlegend": bool(legend),
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left",
                   "x": 0, "font": {"size": 11}, "traceorder": "normal"},
        "hoverlabel": {"font": {"size": 12}, "align": "left"},
        "xaxis": axis(xaxis), "yaxis": axis(yaxis),
    }
    if height:
        layout["height"] = height
    layout.update(extra)
    return layout

def new_fig(title: str, **layout_kwargs) -> go.Figure:
    return go.Figure(layout=base_layout(title, **layout_kwargs))

PLOTLY_CONFIG = {"displaylogo": False}  #toolbar options shown when hovering a chart

def show_chart(where, fig: go.Figure, key: str) -> None: 
    where.plotly_chart(fig, theme=None, key=key, config=PLOTLY_CONFIG)

def empty_fig(message: str, height: int = 300) -> go.Figure:
    fig = new_fig("", height=height, xaxis={"visible": False}, yaxis={"visible": False})
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font={"size": 14})
    return fig

#[7] "at a glance" charts 

def fig_spending_bands(band_2024: pd.Series, y: pd.Series) -> go.Figure:
    """Share of ADULTS vs. share of DOLLARS in each 2024 spending band."""
    counts = band_2024.value_counts().reindex(SPEND_LABELS_SHORT, fill_value=0)
    dollars = y.groupby(band_2024, observed=False).sum().reindex(SPEND_LABELS_SHORT, fill_value=0)
    pct_adults = counts / max(counts.sum(), 1) * 100
    pct_dollars = dollars / dollars.sum() * 100 if dollars.sum() > 0 else dollars * 0.0
    top_band = SPEND_LABELS_SHORT[-1]
    takeaway = (f"{top_band} spenders: {pct_adults[top_band]:.0f}% of adults, "
                f"{pct_dollars[top_band]:.0f}% of dollars")
    fig = new_fig("Adults vs. Dollars by 2024 Spending Band", subtitle=takeaway, height=420,
                  legend=2,
                  barmode="group", bargap=0.3, bargroupgap=0.06,
                  xaxis={"type": "category", "title": {"text": "2024 Total Spending"}},
                  yaxis={"ticksuffix": "%", "rangemode": "tozero"})
    fig.add_bar(x=SPEND_LABELS_SHORT, y=pct_adults, name="Share of Adults",
                marker_color=C["secondary"], customdata=counts.to_numpy(),
                hovertemplate="<b>%{x}</b><br>%{y:.1f}% of adults "
                              "(%{customdata:,} people)<extra></extra>")
    fig.add_bar(x=SPEND_LABELS_SHORT, y=pct_dollars, name="Share of All 2024 Dollars",
                marker_color=C["primary"], customdata=dollars.to_numpy(),
                hovertemplate="<b>%{x}</b><br>%{y:.1f}% of all 2024 spending "
                              "($%{customdata:,.0f})<extra></extra>")
    return fig


def fig_concentration(y: pd.Series) -> go.Figure:
    """Cumulative share of spending held by the top X% of spenders."""
    values = np.sort(y.to_numpy(dtype=float))[::-1]
    n, total = len(values), values.sum()
    if n == 0 or total <= 0:
        return empty_fig("No 2024 spending in this selection", height=380)
    if n < 10:
        return empty_fig(f"Only {n} adults selected: too few to show how spending is concentrated",
                         height=380)
    cum_share = np.cumsum(values) / total * 100
    people = np.arange(1, n + 1) / n * 100
    keep = np.unique(np.linspace(0, n - 1, min(n, 300)).round().astype(int))  # light figure
    top10 = cum_share[max(1, n * 10 // 100) - 1]
    fig = new_fig("How Concentrated Is 2024 Spending?", height=420, legend=2,
                  subtitle=f"The top 10% of adults account for {top10:.0f}% of all dollars",
                  xaxis={"ticksuffix": "%", "range": [0, 100], "dtick": 25,
                         "title": {"text": "Adults, Ranked From Highest to Lowest Spender"}},
                  yaxis={"ticksuffix": "%", "range": [0, 103],
                         "title": {"text": "Share of All 2024 Spending"}})
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="If Everyone Spent the Same",
                    line={"color": C["neutral"], "width": 1.5, "dash": "dot"}, hoverinfo="skip")
    fig.add_scatter(x=np.r_[0, people[keep]], y=np.r_[0, cum_share[keep]], mode="lines",
                    name="Actual 2024 Spending", line={"color": C["primary"], "width": 2.5},
                    hovertemplate="Top %{x:.1f}% of adults hold "
                                  "%{y:.1f}% of spending<extra></extra>")
    marks = [(p, cum_share[n * p // 100 - 1]) for p in (1, 10, 50) if n * p // 100 >= 1]
    fig.add_scatter(x=[p for p, _ in marks], y=[s for _, s in marks], mode="markers+text",
                    text=[f"Top {p}% → {s:.0f}%" for p, s in marks],
                    textposition=["bottom right" if p == 50 else "middle right" for p, _ in marks],
                    marker={"size": 9, "color": C["primary"],
                            "line": {"color": C["surface"], "width": 2}},
                    showlegend=False, hoverinfo="skip")
    return fig


def fig_prior_vs_next(sel: pd.DataFrame, band_2023: pd.Series, min_n: int) -> go.Figure:
    """Mean 2024 Spending (bars) vs. Mean 2023 Spending (line) for each 2023 Band.
    """
    d = pd.DataFrame({"band": band_2023, "y24": sel[OUTCOME], "y23": sel[PRIOR_SPEND]})
    g = d.groupby("band", observed=True).agg(n=("y24", "size"), mean24=("y24", "mean"),
                                             mean23=("y23", "mean"))
    g = g[g["n"] >= min_n]
    if g.empty:
        return empty_fig(f"No 2023 spending band has {min_n}+ adults", height=380)
    x = g.index.astype(str).tolist()
    if len(g) > 1 and g["mean24"].iloc[-1] < g["mean23"].iloc[-1] and \
            g["mean24"].iloc[0] > g["mean23"].iloc[0]:
        takeaway = "Yes, partly: big spenders usually spend less the next year"
    else:
        takeaway = "Bars = 2024 average · line = the same adults' 2023 average"
    fig = new_fig("Does Last Year Predict Next Year?", subtitle=takeaway, height=420, legend=2,
                  bargap=0.35,
                  xaxis={"type": "category", "title": {"text": "Total Spending in 2023"}},
                  yaxis={"tickprefix": "$", "tickformat": "~s", "rangemode": "tozero"})
    fig.add_bar(x=x, y=g["mean24"], name="2024 Average", marker_color=C["primary"],
                customdata=np.c_[g["n"], g["mean23"]],
                hovertemplate="<b>2023 Spending %{x}</b><br>Mean 2024: $%{y:,.0f}"
                              "<br>Mean 2023: $%{customdata[1]:,.0f}"
                              "<br>Adults: %{customdata[0]:,.0f}<extra></extra>")
    fig.add_scatter(x=x, y=g["mean23"], mode="lines+markers",
                    name="2023 Average (If Next Year = Last Year)",
                    line={"color": C["ink"], "width": 2},
                    marker={"size": 8, "color": C["ink"], "line": {"color": C["surface"], "width": 2}},
                    hoverinfo="skip")
    return fig

#[8] variable explorer

def fig_group_stat(summary: pd.DataFrame, stat: str, overall: float, show_ci: bool,
                   min_n: int) -> go.Figure:
#Horizontal bars of the chosen statistic per group, with 95% CIs and an overall line.
#name="Model-predicted mean" after adding pred_mean in group_summary().
    if summary.empty:  #'Missing' hidden and everyone selected is missing this variable
        return empty_fig("No answers for this variable in the current selection")
    s = summary[~summary["small"]]
    if s.empty:
        return empty_fig(f"No group has at least {min_n} adults")
    order = s["group"].astype(str).tolist()
    subtitle = f"Dashed line = all selected adults ({fmt_stat(overall, stat)})"
    if show_ci:
        subtitle += " · thin lines on each bar = 95% confidence range"
    fig = new_fig(f"{STATS[stat]['label']} by Group", subtitle=subtitle, legend=True,
                  height=max(320, 44 * len(order) + 150), barmode="overlay", bargap=0.3,
                  xaxis={"rangemode": "tozero", **axis_format(stat)},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": order,
                         "autorange": "reversed"})
    for flag, color in ((HIGHER, C["higher"]), (SIMILAR, C["neutral"]), (LOWER, C["lower"])):
        d = s[s["flag"] == flag]
        if d.empty:
            continue
        error = None
        if show_ci:
            error = {"type": "data", "symmetric": False,
                     "array": (d["hi"] - d["value"]).clip(lower=0),
                     "arrayminus": (d["value"] - d["lo"]).clip(lower=0),
                     "color": C["ink"], "thickness": 1.2, "width": 5}
        fig.add_bar(
            y=d["group"].astype(str), x=d["value"], orientation="h", name=flag,
            marker_color=color, error_x=error,
            customdata=np.c_[d["n"], d["lo"], d["hi"]],
            hovertemplate="<b>%{y}</b><br>" + STATS[stat]["label"] + ": " + hover_value(stat, "x")
                          + "<br>95% CI: " + hover_value(stat, "customdata[1]") + " to "
                          + hover_value(stat, "customdata[2]")
                          + "<br>Adults: %{customdata[0]:,.0f}<extra></extra>")
    fig.add_vline(x=overall, line={"color": C["ink"], "width": 1.5, "dash": "dash"})
    return fig


def fig_group_composition(grp: pd.Series, band_detail: pd.Series,
                          order: list[str]) -> go.Figure:
#100% stacked bars of how each group splits across five 2024 spending bands
    if not order:
        return empty_fig("No groups to show")
    d = pd.DataFrame({"g": grp.astype(str), "b": band_detail})
    d = d[d["g"].isin(order)]
    labels = list(band_detail.cat.categories)
    counts = (d.groupby(["g", "b"], observed=True).size().unstack("b")
              .reindex(index=order, columns=labels).fillna(0))
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    shade = "darkest" if current_theme() == "light" else "brightest"  #band_ramp runs the other way
    fig = new_fig("Where Each Group Falls in 2024 Spending",
                  subtitle=f"Share of each group in five 2024 spending bands ({shade} = top 20%)",
                  legend=2, height=max(340, 44 * len(order) + 170), barmode="stack",
                  bargap=0.3, xaxis={"range": [0, 100], "ticksuffix": "%"},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": order,
                         "autorange": "reversed"})
    for i, band in enumerate(labels):
        fig.add_bar(y=order, x=pct[band], orientation="h", name=band,
                    marker={"color": C["band_ramp"][i], "line": {"color": C["surface"], "width": 1}},
                    customdata=counts[band].to_numpy(),
                    hovertemplate="<b>%{y}</b><br>" + band
                                  + ": %{x:.1f}% (%{customdata:,.0f} adults)<extra></extra>")
    return fig

def table_group_summary(summary: pd.DataFrame, stat: str, title: str) -> go.Figure:
    s = summary.reset_index(drop=True)
    change = s["mean"] - s["mean23"]
    header = ["Group", "Adults", "% of Selection", "Mean 2024", "Median 2024",
              "% High-cost", "% Spent $0", "Mean 2023", "Change in Mean"]
    cells = [
        s["group"].astype(str).tolist(),
        [f"{n:,}" for n in s["n"]],
        [fmt_pct(v) for v in s["pct_sel"]],
        [fmt_dollars(v) for v in s["mean"]],
        [fmt_dollars(v) for v in s["median"]],
        [fmt_pct(v) for v in s["pct_high"]],
        [fmt_pct(v) for v in s["pct_zero"]],
        [fmt_dollars(v) for v in s["mean23"]],
        [("+" if v >= 0 else "-") + fmt_dollars(abs(v)) for v in change],
    ]
    #the selected statistic's column is tinted red/blue when the group is clearly above/below overall
    stat_col = {"mean": 3, "median": 4, "pct_high": 5, "pct_zero": 6}[stat]
    tint = {HIGHER: C["tint_higher"], LOWER: C["tint_lower"]}
    fills = [[C["tint_small"] if small else tint.get(flag, C["table_cell"]) if j == stat_col
              else C["table_cell"] for flag, small in zip(s["flag"], s["small"])]
             for j in range(len(header))]
    table = go.Table(
        columnorder=list(range(len(header))), columnwidth=[34, 12, 13, 14, 14, 12, 12, 14, 14],
        header={"values": [f"<b>{h}</b>" for h in header], "fill_color": C["table_header"],
                "font": {"color": C["table_header_text"], "size": 12},
                "line_color": "rgba(255,255,255,0.2)", "align": ["left", "center"], "height": 28},
        cells={"values": cells, "fill_color": fills,
               "font": {"color": C["table_text"], "size": 12},
               "line_color": "rgba(255,255,255,0.2)", "align": ["left", "center"], "height": 26})
    layout = {"title": {"text": title, "x": 0, "font": {"color": C["primary"], "size": 15}},
              "font": {"family": FONT_FAMILY}, "paper_bgcolor": C["paper"],
              "margin": {"l": 0, "r": 10, "b": 10, "t": 30}, "height": 26 * len(s) + 95}
    return go.Figure(data=[table], layout=layout)

#[8] strongest associations

def fig_associations(top: pd.DataFrame, highlight: str) -> go.Figure:
#Ranked bars of correlation with log 2024 spending
    if top.empty:
        return empty_fig("No variables to rank in this selection")
    labels = [f"{label}  ·  {BLOCKS[block]['short']}"
              for label, block in zip(top["label"], top["block"])]
    colors = [C["primary"] if highlight in ("", block) else C["muted"] for block in top["block"]]
    limit = max(0.05, float(top["r"].abs().max()) * 1.1)
    lead = top.iloc[0]
    subtitle = f"Strongest link: {lead['label']} (r = {lead['r']:+.2f})"
    if highlight:
        subtitle += f" · highlighted: {BLOCKS[highlight]['label']}"
    fig = new_fig(f"Top {len(top)} 2023 Variables Linked to 2024 Spending", subtitle=subtitle,
                  height=26 * len(top) + 150, bargap=0.3,
                  xaxis={"range": [-limit, limit], "zeroline": False,
                         "title": {"text": "Correlation (r):  ← Lower · Higher Spending →"}},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": labels,
                         "autorange": "reversed"})
    fig.add_bar(x=top["r"], y=labels, orientation="h", marker_color=colors,
                customdata=np.c_[top["n"]],
                hovertemplate="<b>%{y}</b><br>r = %{x:.3f}<br>Adults with data: "
                              "%{customdata[0]:,.0f}<extra></extra>")
    fig.add_vline(x=0, line={"color": C["ink"], "width": 1})
    return fig

#[8] two variables at once

def fig_heatmap(val: pd.DataFrame, cnt: pd.DataFrame, stat: str, min_n: int,
                row_label: str, col_label: str) -> go.Figure:
    """Heatmap of the chosen statistic for every combination of two variables."""
    if val.empty:
        return empty_fig("No data for this combination")
    enough = cnt.to_numpy() >= min_n
    z = np.where(enough, val.to_numpy(dtype=float), np.nan)
    rows_ok = list(zip(val.to_numpy(dtype=float), enough))
    text = [[fmt_stat(v, stat) if ok else "" for v, ok in zip(row_v, row_ok)]
            for row_v, row_ok in rows_ok]  #too-small cells stay blank
    hover = [[fmt_stat(v, stat) if ok else f"too few adults (under {min_n})"
              for v, ok in zip(row_v, row_ok)] for row_v, row_ok in rows_ok]
    subtitle = ""
    if np.isfinite(z).any():  #takeaway: the highest and lowest cells
        hi = np.unravel_index(np.nanargmax(z), z.shape)
        lo = np.unravel_index(np.nanargmin(z), z.shape)
        subtitle = (f"Highest: {val.index[hi[0]]} · {val.columns[hi[1]]} ({fmt_stat(z[hi], stat)}); "
                    f"lowest: {val.index[lo[0]]} · {val.columns[lo[1]]} ({fmt_stat(z[lo], stat)})")
    colorbar = {"title": {"text": STATS[stat]["short"]}}
    colorbar.update({k: v for k, v in axis_format(stat).items() if k != "tickformat"})
    fig = new_fig(f"{STATS[stat]['label']} by {row_label} and {col_label}", subtitle=subtitle,
                  height=max(320, 52 * len(val) + 170), grid=False,
                  plot_bgcolor=C["paper"],  # blank (too-small) cells read as "no data"
                  xaxis={"type": "category", "title": {"text": col_label}},
                  yaxis={"type": "category", "autorange": "reversed",
                         "title": {"text": row_label}})
    fig.add_trace(go.Heatmap(
        z=z, x=[str(c) for c in val.columns], y=[str(r) for r in val.index], text=text,
        hovertext=hover, texttemplate="%{text}", textfont={"size": 12}, colorscale=C["heat_scale"],
        xgap=3, ygap=3, customdata=cnt.to_numpy(), colorbar=colorbar,
        hovertemplate=f"<b>{row_label}: %{{y}}<br>{col_label}: %{{x}}</b><br>"
                      f"{STATS[stat]['label']}: %{{hovertext}}<br>Adults: %{{customdata:,}}"
                      "<extra></extra>"))
    return fig

#[8] conditions 

def fig_conditions(cond: pd.DataFrame, stat: str, overall: float, min_n: int,
                   top_n: int) -> go.Figure:
#the chosen statistic for adults WITHOUT (light dot) vs. WITH (dark dot) each condition.
    if cond.empty:  #no condition in this list varies within the selection
        return empty_fig("No condition in this list varies within the current selection", height=400)
    d = cond[~cond["small"]].sort_values("value", ascending=False).head(top_n)
    if d.empty:
        return empty_fig(f"No condition has {min_n}+ adults in this selection", height=400)
    labels = d["label"].tolist()
    lead = d.iloc[0]  #takeaway: the condition with the highest value
    name = lead["label"] if len(lead["label"]) <= 45 else lead["label"][:44] + "…"
    times = f", {lead['ratio']:.1f}×" if np.isfinite(lead["ratio"]) else ""
    fig = new_fig(f"{STATS[stat]['label']}: Adults Without vs. With Each Condition",
                  subtitle=f"Highest: {name} ({fmt_stat(lead['value'], stat)} with vs. "
                           f"{fmt_stat(lead['value_without'], stat)} without{times}) · dashed line "
                           f"= all selected adults ({fmt_stat(overall, stat)})",
                  legend=True, height=30 * len(d) + 160,
                  xaxis={"rangemode": "tozero", **axis_format(stat)},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": labels,
                         "autorange": "reversed"})
    xs, ys = [], []
    for label, without, with_ in zip(labels, d["value_without"], d["value"]):
        xs += [without, with_, None]
        ys += [label, label, None]
    fig.add_scatter(x=xs, y=ys, mode="lines", line={"color": C["neutral"], "width": 2},
                    hoverinfo="skip", showlegend=False)
    info = np.c_[d["n_with"], d["prevalence"], d["value_without"], d["value"], d["ratio"]]
    hover = ("<b>%{y}</b><br>With: " + hover_value(stat, "customdata[3]")
             + " (%{customdata[0]:,.0f} adults, %{customdata[1]:.1f}% of selection)"
             + "<br>Without: " + hover_value(stat, "customdata[2]")
             + "<br>With ÷ without: %{customdata[4]:.2f}×<extra></extra>")
    for name, column, color, size in (("Without Condition", "value_without", C["secondary"], 10),
                                      ("With Condition", "value", C["primary"], 11)):
        fig.add_scatter(x=d[column], y=labels, mode="markers", name=name, customdata=info,
                        marker={"size": size, "color": color,
                                "line": {"color": C["surface"], "width": 2}},
                        hovertemplate=hover)
    fig.add_vline(x=overall, line={"color": C["ink"], "width": 1.2, "dash": "dash"})
    return fig

#[8] Find similar adults

def fig_profile_bands(matched: pd.Series, everyone: pd.Series) -> go.Figure:
    labels = list(everyone.cat.categories)
    fig = new_fig("2024 Spending: Matching Adults vs. Everyone", height=360, legend=True,
                  barmode="group", bargap=0.3, bargroupgap=0.06, xaxis={"type": "category"},
                  yaxis={"ticksuffix": "%", "rangemode": "tozero"})
    for name, series, color in (("Matching Adults", matched, C["primary"]),
                                ("All Adults", everyone, C["secondary"])):
        pct = series.value_counts(normalize=True).reindex(labels, fill_value=0) * 100
        fig.add_bar(x=labels, y=pct, name=name, marker_color=color,
                    hovertemplate="<b>%{x}</b><br>" + name + ": %{y:.1f}%<extra></extra>")
    return fig

@st.cache_resource(show_spinner="Loading the predictive models...")
def load_models(path_str: str, file_modified: float) -> dict:
    import joblib  
    with warnings.catch_warnings():
        warnings.simplefilter("ignore") 
        return joblib.load(path_str)

def get_models() -> tuple[dict | None, str]:
    if not MODEL_PATH.exists():
        return None, f"Model file not found: `{MODEL_PATH.relative_to(APP_DIR).as_posix()}`."
    try:
        bundle = load_models(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        import sklearn
    except ImportError:
        return None, "This tab needs scikit-learn 1.9. Run `pip install -r requirements.txt`."
    except Exception as err:  
        return None, (f"Could not load `{MODEL_PATH.name}` ({type(err).__name__}: {err}). "
                      "It was saved with scikit-learn 1.9; install that version.")
    note = ""
    if not sklearn.__version__.startswith("1.9"):
        note = (f"scikit-learn {sklearn.__version__} is installed, but the models were saved with "
                "1.9, so results may differ slightly from the notebook.")
    return bundle, note

def persona_label(name: str) -> tuple[str, str, str]:
    return PERSONAS.get(name, (name.replace("_", " ").title(), "👤", ""))

def find_persona(bundle: dict, answers: dict) -> dict:
    #"match" turns the 6 distances into shares that add to 100% 
    X = pd.DataFrame([answers])[bundle["profile_questions"]].astype(float)
    pm = bundle["persona_model"]
    pcs = pm[:-1].transform(X)  #impute, scale, then PCA scores (1 x 10)
    dist = pm[-1].transform(pcs)[0]  #distance to each persona's center
    names = [bundle["persona_names"][i] for i in range(len(dist))]
    closeness = 1 / np.maximum(dist, 1e-9) ** 2
    match = pd.Series(closeness / closeness.sum(), index=names).sort_values(ascending=False)
    return {"persona": names[int(np.argmin(dist))], "pcs": pcs[0], "match": match}

@st.cache_data(show_spinner=False)
def persona_space(_bundle: dict, _df: pd.DataFrame, cache_key: tuple) -> dict:
    #every adult's spot on the first two principal components (background of the persona map) plus
    pm = _bundle["persona_model"]
    pcs = pm[:-1].transform(_df[_bundle["profile_questions"]])[:, :2]
    rng = np.random.default_rng(RANDOM_SEED)
    keep = rng.choice(len(pcs), size=min(len(pcs), 3500), replace=False)  #lighter chart
    points = pcs[keep] + rng.normal(0, 0.08, size=(len(keep), 2))  #many identical answers
    centers = {_bundle["persona_names"][i]: c[:2] for i, c in enumerate(pm[-1].cluster_centers_)}
    return {"points": points, "centers": centers,
            "pc12_share": float(pm[-2].explained_variance_ratio_[:2].sum())}

def summary_col(summary: pd.DataFrame, *words: str) -> str:
    return next(c for c in summary.columns if all(w in c.lower() for w in words))

def readable_signature(text: str) -> str:
    for var in sorted(PROFILE_SHORT, key=len, reverse=True):  
        text = text.replace(var, PROFILE_SHORT[var])
    return re.sub(r"(\d+(?:\.\d+)?)x\b", lambda m: f"{float(m.group(1)):.0f}×"
                  if float(m.group(1)) >= 10 else f"{float(m.group(1)):g}×", text)

def typical_answers(df: pd.DataFrame, questions: list[str]) -> dict:
    #A "typical adult": median for ages/counts/income, most common answer otherwise. 
    out = {}
    for q in questions:
        s = df[q].dropna()
        if pd.api.types.is_numeric_dtype(s):
            out[q] = float(round(s.median())) if s.nunique() > 2 else float(s.mode().iloc[0])
        else:
            out[q] = s.mode().iloc[0]
    return out

def model_options(bundle: dict, col: str) -> list:
    raw = list(bundle["input_examples"][col])
    order = list(VARIABLES.get(col, {}).get("levels", {}))
    return [v for v in order if v in raw] + [v for v in raw if v not in order]

def answer_text(col: str, value) -> str:
    if col in ("dx_diabetes", "any_limitation", "routine_checkup", "has_usual_source"):
        return "Yes" if value == 1 else "No"
    if col == "poverty_pct":
        return f"{value:,.0f}% of poverty line"
    if col in ("age", "n_conditions"):
        return f"{value:,.0f}"
    return VARIABLES.get(col, {}).get("levels", {}).get(value, str(value).title())

def estimate_cost(bundle: dict, answers: dict) -> dict:
    #Ridge predicts log(1 + 2024 $); np.expm1 converts back to dollars (median-like cost.)
    q = pd.DataFrame([answers])[bundle["questions"]]
    tw = bundle["twins"]
    _, idx = tw["nn"].kneighbors(tw["pre"].transform(q))
    spent = tw["dollars"][idx[0]]  #2024 dollars of the 40 most similar adults
    return {"ridge": max(0.0, float(np.expm1(bundle["ridge"].predict(q)[0]))),  #$0 floor
            "twins": spent, "median": float(np.median(spent)),
            "low": float(np.percentile(spent, 10)), "high": float(np.percentile(spent, 90)),
            "p_zero": float(np.mean(spent == 0)), "p_top": float(np.mean(tw["high"][idx[0]]))}

def answer_effect(bundle: dict, base: dict, col: str, value, versus) -> float:
    #how much one answer changes the ridge estimate vs. another answer
    try:
        rows = pd.DataFrame([{**base, col: value}, {**base, col: versus}])[bundle["questions"]]
        a, b = bundle["ridge"].predict(rows)
        return float(np.expm1(a - b))
    except Exception:  #missing answer or unexpected layout
        return np.nan

def similar_adults_text(est: dict, cutoff: float) -> str:
    n = len(est["twins"])
    n_zero, n_top = round(est["p_zero"] * n), round(est["p_top"] * n)
    spread = (f"9 in 10 spent {fmt_dollars(est['high'])} or less" if est["low"] == 0 else
              f"8 in 10 spent between {fmt_dollars(est['low'])} and {fmt_dollars(est['high'])}")
    top = (f"{n_top} of the {n} {'was' if n_top == 1 else 'were'}" if n_top else "none of them were") + (
        f" among the top 20% of spenders ({fmt_dollars(cutoff)} or more)")
    if est["median"] == 0:  #more than half spent $0
        first, second = f"{n_zero} of the {n} spent nothing", top
    else:
        first = f"about half spent less than {fmt_dollars(est['median'])}"
        second = (f"all {n} had some healthcare spending" if n_zero == 0 else
                  f"{n_zero} of the {n} spent nothing") + ", and " + top
    return (f"Among the {n} adults whose answers are most like yours, {first}, and {spread}. "
            f"{second[0].upper() + second[1:]}. These are real people's 2024 totals, while your "
            "estimate comes from a formula fit to all adults, so the two rarely match exactly.")

def cost_drivers(bundle: dict, answers: dict, typical: dict) -> tuple[pd.Series, float, float]:
    #ridge is a straight line on the log scale
    #the sum over that question's model columns of coefficient x (encoded value - typical encoded value). 
    #exp(piece) is how much that answer multiplies the estimate. 
    pre, ridge = bundle["ridge"][0], bundle["ridge"][-1]
    cols = bundle["questions"]
    you = pre.transform(pd.DataFrame([answers])[cols])[0]
    base = pre.transform(pd.DataFrame([typical])[cols])[0]
    owner = []  #which question each model column belongs to
    for name in pre.get_feature_names_out():
        name = name.removeprefix("missingindicator_")
        owner.append(max((q for q in cols if name == q or name.startswith(q + "_")), key=len))
    pieces = pd.Series(ridge.coef_ * (you - base)).groupby(owner).sum()
    typical_log = float(bundle["ridge"].predict(pd.DataFrame([typical])[cols])[0])
    return pieces, typical_log, typical_log + float(pieces.sum())

def answer_shares(pieces: pd.Series, typical_log: float) -> pd.Series:
    d = pieces[pieces.abs() > 1e-6]
    mult = np.exp(d.to_numpy())  #how much each answer multiplies (1 + estimate)
    n = len(mult)
    weight = np.array([math.factorial(k) * math.factorial(n - 1 - k) for k in range(n)]) / math.factorial(n)
    shares = []
    for i in range(n):
        combos = np.array([1.0])  #combos[k]= sum of products of k of the other multipliers
        for other in np.delete(mult, i):
            combos = np.convolve(combos, [1.0, other])
        shares.append(np.exp(typical_log) * (mult[i] - 1) * float(weight @ combos))
    return pd.Series(shares, index=d.index, dtype=float)

def fig_persona_match(match: pd.Series, best: str) -> go.Figure:
    names = [persona_label(p)[0] for p in match.index]
    fig = new_fig("Your Match With Each Persona",
                  subtitle="Closeness to each · adds up to 100%",
                  height=330, bargap=0.35, xaxis={"range": [0, 118], "ticksuffix": "%", "dtick": 50},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": names,
                         "autorange": "reversed"})
    fig.add_bar(x=match.to_numpy() * 100, y=names, orientation="h",
                marker_color=[C["primary"] if p == best else C["muted"] for p in match.index],
                text=[f"{v:.0%}" for v in match.to_numpy()], textposition="outside", cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Match strength: %{x:.0f}%<extra></extra>")
    return fig

def fig_persona_spending(summary: pd.DataFrame, best: str) -> go.Figure:
    #median 2024 spending of each persona (cheapest first), your persona highlighted
    med = summary[summary_col(summary, "median")].astype(float)
    top = summary[summary_col(summary, "top")].astype(float) * 100
    names = [persona_label(p)[0] for p in summary.index]
    gap = f"{med.max() / med.min():.0f}×" if med.min() > 0 else "far above"
    fig = new_fig("Median 2024 Spending by Persona",
                  subtitle=f"The costliest persona's median is {gap} the cheapest's", height=470,
                  bargap=0.35,
                  xaxis={"tickprefix": "$", "tickformat": "~s", "range": [0, float(med.max()) * 1.3]},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": names,
                         "autorange": "reversed"})
    fig.add_bar(x=med, y=names, orientation="h",
                marker_color=[C["primary"] if p == best else C["secondary"] for p in summary.index],
                text=[fmt_dollars(v) for v in med], textposition="outside", cliponaxis=False,
                customdata=np.c_[top],
                hovertemplate="<b>%{y}</b><br>Median 2024 spending: $%{x:,.0f}<br>In the top 20% of "
                              "spenders: %{customdata[0]:.0f}%<extra></extra>")
    return fig

def fig_persona_map(space: dict, summary: pd.DataFrame, you: np.ndarray, best: str) -> go.Figure:
    #all adults are gray dots, the six persona centers as labeled dots (sized by group share), individual
    pts, centers = space["points"], space["centers"]
    names = list(centers)
    share_col = summary_col(summary, "proportion")
    share = np.array([float(summary.loc[n, share_col]) if n in summary.index else 0.05
                      for n in names])
    x_lo, x_hi = min(-3.2, you[0] - 1.4), max(7.3, you[0] + 0.8)  #room for "You" left of the star
    y_lo, y_hi = min(-4.6, you[1] - 0.8), max(4.4, you[1] + 0.8)
    label_pos = {"generally_healthy": "bottom right", "mobility_impared": "middle right",
                 "needs_daily_living_help": "top left"}
    text_pos = [label_pos.get(n, "top center") for n in names]
    cx, cy = [centers[n][0] for n in names], [centers[n][1] for n in names]
    labels = [persona_label(n)[0] for n in names]
    halo = {"size": 12, "color": C["font"], "shadow": "auto"}
    fig = new_fig("Where You Sit Among the Six Personas",
                  subtitle="Gray dots = other adults · ★ = you", height=470,
                  xaxis={"range": [x_lo, x_hi], "zeroline": False, "showticklabels": False,
                         "title": {"text": "Left = Healthier  ·  Right = More Illness & Limitation"}},
                  yaxis={"range": [y_lo, y_hi], "zeroline": False, "showticklabels": False,
                         "title": {"text": "Down = Needs Daily-Living Help  ·  Up = Heart Disease"}})
    fig.add_scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", hoverinfo="skip", showlegend=False,
                    marker={"size": 3, "color": C["neutral"], "opacity": 0.3})
    fig.add_scatter(x=cx, y=cy, mode="markers+text", text=labels, textposition=text_pos,
                    textfont=halo,
                    marker={"size": 10 + 34 * np.sqrt(share),
                            "color": [C["primary"] if n == best else C["secondary"] for n in names],
                            "line": {"color": C["surface"], "width": 2}},
                    customdata=share * 100, showlegend=False,
                    hovertemplate="<b>%{text}</b><br>%{customdata:.0f}% of adults<extra></extra>")
    fig.add_scatter(x=[you[0]], y=[you[1]], mode="markers+text", text=["You"],
                    textposition="middle left", textfont={**halo, "size": 13},
                    marker={"symbol": "star", "size": 22, "color": C["ink"],
                            "line": {"color": C["surface"], "width": 1.5}},
                    showlegend=False, hovertemplate="<b>You</b><extra></extra>")
    return fig

PERSONA_TABLE_FORMATS = {
    "Median 2024": ("$%,d", "Half of this persona's adults spent less than this in 2024 (all payers)."),
    "Top-20%": ("%.0f%%", "Share whose 2024 spending was in the top 20% of all adults."),
    "Spent $0": ("%.0f%%", "Share with no healthcare spending in 2024."),
    "% of Adults": ("%.0f%%", f"Share of the {N_TRAIN:,} training adults the personas were built on "
                              "who fall in this persona."),
    "Avg Age": ("%.0f", "Average age."),
    "Fair/Poor Health": ("%.0f%%", "Share who rate their own health fair or poor."),
}
TRAITS_COL = "Top Traits (× as Common as Average)"

def persona_table(summary: pd.DataFrame, best: str):
    #the six personas rdered cheapest to most expensive.
    #individual persona's row highlighted.
    s = summary
    pct = lambda *words: (s[summary_col(s, *words)] * 100).to_numpy()
    table = pd.DataFrame({
        "Persona": [f"{persona_label(p)[1]} {persona_label(p)[0]}" + ("  ← you" if p == best else "")
                    for p in s.index],
        TRAITS_COL: [", ".join(readable_signature(str(v)).split(", ")[:2])  #top two fit on screen
                     for v in s[summary_col(s, "signature")]],
        "Median 2024": s[summary_col(s, "median")].round().astype(int).to_numpy(),
        "Top-20%": pct("top"),
        "Spent $0": pct("$0"),
        "% of Adults": pct("proportion"),
        "Avg Age": s[summary_col(s, "avg", "age")].to_numpy(),
        "Fair/Poor Health": pct("fair"),
    }, index=s.index)
    tint = f"background-color: {C['tint_match']}"
    return table.style.apply(lambda row: [tint if row.name == best else ""] * len(row), axis=1)

def fig_cost_spectrum(est: dict, everyone: np.ndarray) -> go.Figure:
    #share of people in each 2024 spending range 
    #your 40 most similar adults vs. all adults. 
    def share_by_range(values) -> pd.Series:
        ranges = pd.cut(pd.Series(values, dtype=float), SPEND_EDGES, right=False,
                        labels=SPEND_LABELS_SHORT)
        return ranges.value_counts().reindex(SPEND_LABELS_SHORT, fill_value=0)
    twin_counts = share_by_range(est["twins"])
    twin_pct = twin_counts / twin_counts.sum() * 100
    all_pct = share_by_range(everyone) / len(everyone) * 100
    #range with your estimate
    spot = int(np.searchsorted(SPEND_EDGES, round(est["ridge"]), side="right")) - 1
    y_top = float(max(twin_pct.max(), all_pct.max())) * 1.35 + 8  #room for labels above the bars
    fig = new_fig("Your Estimate vs. What Adults Actually Spent in 2024",
                  subtitle="Share of people in each 2024 spending range (Shaded area is the range with your "
                           "estimate)", height=420, legend=True, barmode="group", bargap=0.25,
                  bargroupgap=0.06,
                  xaxis={"type": "category", "title": {"text": "2024 Healthcare Spending (All Payers)"}},
                  yaxis={"ticksuffix": "%", "range": [0, y_top], "title": {"text": "Share of People"}})
    fig.add_vrect(x0=spot - 0.5, x1=spot + 0.5, fillcolor=C["tint_match"], opacity=1, layer="below",
                  line={"color": C["primary"], "width": 1.5, "dash": "dot"})  #outline: the tint is faint
    fig.add_bar(x=SPEND_LABELS_SHORT, y=twin_pct, name="Your 40 Most Similar Adults",
                marker_color=C["primary"], customdata=twin_counts.to_numpy(),
                text=[f"{n}/40" if n else "" for n in twin_counts], textposition="outside",
                textfont={"size": 11, "color": C["font"]}, cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>%{customdata} of your 40 most similar adults "
                              "(%{y:.0f}%)<extra></extra>")
    fig.add_bar(x=SPEND_LABELS_SHORT, y=all_pct, name="All Adults", marker_color=C["secondary"],
                hovertemplate="<b>%{x}</b><br>%{y:.1f}% of all adults<extra></extra>")
    fig.add_annotation(x=spot, y=y_top, yanchor="top", xanchor="center", showarrow=False,
                       text=f"<b>Your estimate<br>{fmt_estimate(est['ridge'])}</b>",
                       font={"size": 12, "color": C["font"]})  #two lines fit inside the band
    return fig

def fig_cost_drivers(shares: pd.Series, pieces: pd.Series, labels: dict, typical_log: float,
                     typical_hover: str) -> go.Figure:
    d = pd.concat([shares[shares > 0].sort_values(ascending=False),
                   shares[shares < 0].sort_values()])
    if d.empty:
        return empty_fig("These are the typical adult's answers.<br>Change any answer above and press "
                         "the button<br>to see what moves your estimate.", height=330)
    start = float(np.expm1(typical_log))
    running = start + np.r_[0.0, np.cumsum(d.to_numpy())]
    names = ["Typical adult"] + [labels[q] for q in d.index] + ["Your estimate"]

    def step_text(s: float) -> str:  #cents for steps under $1 (no "−$0")
        a = abs(s)
        return ("+" if s >= 0 else "−") + (fmt_dollars(a) if a >= 1 else f"${a:.2f}" if a >= 0.005
                                           else "<$0.01")
    alone = np.expm1(typical_log + pieces[d.index].to_numpy()) / start - 1  #one answer changed
    text = [fmt_dollars(start)] + [step_text(s) for s in d] + [fmt_estimate(running[-1])]
    hover = ([typical_hover]
             + [f"Share of the gap between a typical adult and you: {step_text(s)}<br>On its own, this "
                f"answer changes a typical adult's estimate by {a:+.0%}" for s, a in zip(d, alone)]
             + ["The model's estimate for your answers"])
    top = max(float(running.max()), 1.0)
    rough = top * 1.18 / 5
    mag = 10 ** np.floor(np.log10(rough))
    tick_step = next(m * mag for m in (1, 2, 2.5, 5, 10) if rough <= m * mag)
    ticks = np.arange(0, top * 1.18, tick_step)
    fig = new_fig("How Your Answers Change the Estimate",
                  subtitle="From a typical adult to you · answers that raise it, then those that lower "
                           "it, biggest first",
                  height=max(330, 38 * len(names) + 130),
                  xaxis={"range": [-0.22 * top, top * 1.18], "tickvals": ticks.tolist(),
                         "ticktext": [fmt_dollars(t) for t in ticks], "zeroline": False,
                         "title": {"text": "Estimated 2024 Spending"}},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": names,
                         "autorange": "reversed"})
    fig.add_trace(go.Waterfall(
        orientation="h", y=names, x=[start, *d.to_numpy(), running[-1]],
        measure=["absolute"] + ["relative"] * len(d) + ["total"],
        text=text, textposition="outside", cliponaxis=False, textfont={"color": C["font"]},
        increasing={"marker": {"color": C["higher"]}}, decreasing={"marker": {"color": C["lower"]}},
        totals={"marker": {"color": C["primary"]}},
        connector={"line": {"color": C["neutral"], "width": 1}},
        customdata=hover, hovertemplate="<b>%{y}</b><br>%{customdata}<extra></extra>"))
    return fig

def fig_model_accuracy() -> go.Figure:
    #each model's test R² shown as the % of the differences in spending it explains
    base = next(r2 for label, r2, _ in MODEL_TEST_R2 if label == ACCURACY_BASELINE)
    names = [label for label, _, _ in MODEL_TEST_R2]
    explained = [r2 * 100 for _, r2, _ in MODEL_TEST_R2]
    colors = [C["primary"] if "your estimate" in n else C["muted"] if "comparison" in n
              else C["secondary"] for n in names]
    fig = new_fig("How Close Do 11 Questions Get to All 123?",
                  subtitle="Share of the differences in 2024 spending each model explains, tested on "
                           "1,416 adults it never saw", height=360, bargap=0.3,
                  xaxis={"range": [0, 100], "ticksuffix": "%", "dtick": 25,
                         "title": {"text": "Share of Differences in Spending Explained"}},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": names,
                         "autorange": "reversed"})
    fig.add_bar(x=explained, y=names, orientation="h", marker_color=colors,
                text=[f"{v:.0f}%" for v in explained], textposition="outside", cliponaxis=False,
                customdata=[[r2, model, f"{r2 / base:.0%}"] for _, r2, model in MODEL_TEST_R2],
                hovertemplate="<b>%{y}</b><br>Explains %{x:.0f}% of the differences (test R² "
                              "%{customdata[0]:.3f})<br>%{customdata[2]} as much as the ridge model "
                              "with all 123 predictors<br>Method: %{customdata[1]}<extra></extra>")
    return fig

def model_r2(label: str) -> float:
    return next(r2 for _, name, r2, *_ in MODEL_RESULTS if name == label)

def fig_model_leaderboard() -> go.Figure:
    #every model's test R² as the % of the differences in 2024 spending it explains,
    #colored by what information it was allowed to use (★ = best in its group)
    colors = {BASELINE: C["muted"], WITH_BILLS: C["secondary"], NO_BILLS: C["primary"]}
    best = {g: max(r2 for gg, _, r2, *_ in MODEL_RESULTS if gg == g) for g in colors}

    def tick(group: str, label: str, r2: float) -> str:
        text = label + (" ★" if group != BASELINE and r2 == best[group] else "")
        return f"<b>{text}</b>" if label == APP_MODEL else text
    ticks = [tick(g, label, r2) for g, label, r2, *_ in MODEL_RESULTS]
    fig = new_fig("Which Model Predicts 2024 Spending Best?",
                  subtitle=f"Share of the differences in 2024 spending each model explains, scored on "
                           f"{N_TEST:,} adults it never saw",
                  height=34 * len(MODEL_RESULTS) + 170, legend=True, barmode="overlay", bargap=0.3,
                  xaxis={"range": [0, 100], "ticksuffix": "%", "dtick": 25,
                         "title": {"text": "Share of Differences in 2024 Spending Explained (Test R²)"}},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": ticks,
                         "autorange": "reversed"})
    for group, color in colors.items():
        rows = [(t, r) for t, r in zip(ticks, MODEL_RESULTS) if r[0] == group]
        fig.add_bar(x=[r[2] * 100 for _, r in rows], y=[t for t, _ in rows], orientation="h",
                    name=group, marker_color=color,
                    text=[f"{r[2]:.0%}" for _, r in rows], textposition="outside", cliponaxis=False,
                    customdata=[[r[2], r[3], r[4]] for _, r in rows],
                    hovertemplate="<b>%{y}</b><br>Explains %{x:.1f}% of the differences (test R² "
                                  "%{customdata[0]:.3f})<br>Method: %{customdata[1]}<br>Source: "
                                  "%{customdata[2]}<extra></extra>")
    return fig

def fig_block_shares() -> go.Figure:
    order = sorted(BLOCK_SHARES, key=BLOCK_SHARES.get, reverse=True)
    names = [BLOCKS[b]["label"] for b in order]
    fig = new_fig("Which Types of Information Matter Most?",
                  subtitle="Each type's share of what ridge with all 137 predictors explains",
                  height=330, bargap=0.3,
                  xaxis={"range": [0, 55], "ticksuffix": "%", "dtick": 10,
                         "title": {"text": "Share of the Model's Accuracy"}},
                  yaxis={"type": "category", "categoryorder": "array", "categoryarray": names,
                         "autorange": "reversed"})
    fig.add_bar(x=[BLOCK_SHARES[b] for b in order], y=names, orientation="h",
                marker_color=[C["primary"] if b == order[0] else C["secondary"] for b in order],
                text=[f"{BLOCK_SHARES[b]:.0f}%" for b in order], textposition="outside",
                cliponaxis=False, customdata=np.c_[[BLOCK_ALONE[b] * 100 for b in order]],
                hovertemplate="<b>%{y}</b><br>Share of the model's accuracy: %{x:.1f}%<br>Used on its "
                              "own, this type explains %{customdata[0]:.0f}% of the differences"
                              "<extra></extra>")
    return fig

def fig_pca_variance(bundle: dict) -> go.Figure:
    #how much of the variation in the 21 health answers the kept principal components hold
    ratio = bundle["persona_model"][-2].explained_variance_ratio_
    cum = np.cumsum(ratio) * 100
    x = [str(i) for i in range(1, len(ratio) + 1)]
    fig = new_fig(f"Step 1 · PCA: 21 Answers → {len(ratio)} Summary Scores",
                  subtitle=f"{len(ratio)} scores keep {cum[-1]:.0f}% of the variation in the answers",
                  height=320, bargap=0.25,
                  xaxis={"type": "category", "title": {"text": "Summary Scores Kept (Principal Components)"}},
                  yaxis={"range": [0, 100], "ticksuffix": "%", "dtick": 25,
                         "title": {"text": "Variation Kept"}})
    fig.add_bar(x=x, y=cum, marker_color=C["secondary"], customdata=ratio * 100,
                hovertemplate="<b>%{x} scores</b><br>Keep %{y:.0f}% of the variation<br>This score "
                              "adds %{customdata:.1f}%<extra></extra>")
    fig.add_hline(y=70, line={"color": C["ink"], "width": 1.2, "dash": "dash"},
                  annotation_text="70% target", annotation_position="top left",
                  annotation_font={"size": 11, "color": C["font"]})
    return fig

def fig_silhouette() -> go.Figure:
    #silhouette score for each number of personas tried, chosen k highlighted
    ks = list(SILHOUETTE)
    fig = new_fig("Step 2 · K-Means: How Many Personas?",
                  subtitle=f"Higher = more clearly separated groups · we chose {N_PERSONAS}",
                  height=320, bargap=0.3,
                  xaxis={"type": "category", "title": {"text": "Number of Personas (k)"}},
                  yaxis={"range": [0, 0.52], "title": {"text": "Silhouette Score"}})
    fig.add_bar(x=[str(k) for k in ks], y=list(SILHOUETTE.values()),
                marker_color=[C["primary"] if k == N_PERSONAS else C["muted"] for k in ks],
                text=[f"{v:.2f}" for v in SILHOUETTE.values()], textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>k = %{x}</b><br>Silhouette score: %{y:.3f}<extra></extra>")
    return fig

#[5] page: header + sidebar filters

if not DATA_PATH.exists():
    st.error(f"Could not find the data file:\n\n`{DATA_PATH}`\n\nPut "
             "`meps_health_expenditures_v1.csv` next to streamlit_app.py (or edit DATA_PATH).")
    st.stop()

data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
df, groups, bands = data["df"], data["groups"], data["bands"]
registry, cutoff = data["registry"], data["cutoff"]
N_ALL = len(df)
VARS_BY_BLOCK = {b: [v for v, spec in registry.items() if spec["block"] == b] for b in BLOCKS}
VARS_BY_BLOCK = {b: v for b, v in VARS_BY_BLOCK.items() if v}  # drop empty blocks

#Header  
t1, t2 = st.columns((0.07, 1))
if LOGO_PATH.exists():
    t1.image(str(LOGO_PATH), width=120)
else:
    t1.markdown("<div style='font-size:3.4rem;line-height:1.15'>🏥</div>",
                unsafe_allow_html=True)
t2.title("Predicting the Price of Health: What Drives Next-Year Healthcare Spending?")
t2.markdown(
    f"Using what we know about **{N_ALL:,} U.S. adults in 2023** to predict how much their "
    "healthcare will cost in **2024**, and which kinds of information matter most. "
    "Data comes from Medical Expenditure Panel Survey (MEPS) HC-257 2023. "
    "[MEPS Codebook](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_codebook.jsp?PUFId=H257)")

#Sidebar has population filters + display options
AGE_MIN, AGE_MAX = int(df["age"].min()), int(df["age"].max())
FILTER_COLS = [(col, label) for col, label in SIDEBAR_FILTERS if col in groups]

def filter_options(col: str) -> list[str]:
    return [c for c in groups[col].cat.categories if c != MISSING]

def reset_filters() -> None:
    st.session_state["f_age"] = (AGE_MIN, AGE_MAX)
    for col, _ in FILTER_COLS:
        st.session_state[f"f_{col}"] = []

with st.sidebar:
    st.header("Filter the Population")
    st.caption("Choose which adults to look at. Leave a box empty to include everyone.")
    age_range = st.slider("Age in 2023", AGE_MIN, AGE_MAX, (AGE_MIN, AGE_MAX), key="f_age")
    chosen = {col: st.multiselect(label, filter_options(col), key=f"f_{col}", placeholder="All")
              for col, label in FILTER_COLS}
    st.button("Reset Filters", on_click=reset_filters, icon=":material/restart_alt:")
    st.caption("Filters update the five cards at the top, the three 'Spending at a Glance' "
               "charts, and the Variable Explorer, Strongest Associations, Variable Interactions "
               f"and Conditions tabs. The Overview text and findings, Predictive Models and Look "
               f"Up a Profile always use all {N_ALL:,} adults.")

    st.divider()
    st.header("Display Options")
    stat = st.radio("Spending Measure", list(STATS), format_func=lambda k: STATS[k]["label"],
                    key="stat", help="Used by the Variable Explorer, Variable Interactions and "
                                     "Conditions tabs. The median is the 'typical' adult; the mean "
                                     "is pulled up by a few very large bills.")
    min_n = st.slider("Hide Groups With Fewer Adults Than", 10, 200, DEFAULT_MIN_N, step=10,
                      key="min_n", help="Small groups give noisy numbers. Hidden groups still "
                                        "appear (grayed out) in the explorer's table.")
    show_missing = st.toggle("Show 'Missing' as Its Own Group", value=True, key="show_missing",
                             help="About 31% of adults skipped the mail-in part of the survey "
                                  "(the self-administered questionnaire, SAQ). They spent less, so "
                                  "their 'Missing' group carries real information.")
    show_ci = st.toggle("Show 95% Confidence Ranges", value=True, key="show_ci",
                        help="The range the true group value most likely falls in, given that we "
                             "only surveyed a sample of adults.")

#apply filters
mask = df["age"].between(*age_range)
for col, picked in chosen.items():
    if picked:
        mask &= groups[col].isin(picked)
sel, gsel, bsel = df[mask], groups[mask], bands[mask]
n_sel = len(sel)
is_filtered = n_sel < N_ALL

with st.sidebar:
    st.divider()
    st.caption(f"**{n_sel:,}** of {N_ALL:,} adults selected ({n_sel / N_ALL:.0%}).")

if n_sel == 0:
    st.warning("No adults match these filters. Loosen a filter or press **Reset Filters**.")
    st.stop()

#[6]page: KPI metric row
with st.container():
    y24, y23 = sel[OUTCOME], sel[PRIOR_SPEND]
    mean24, mean23 = y24.mean(), y23.mean()
    med24, med23 = y24.median(), y23.median()
    high_pct, high_pct_all = sel[HIGH_COST].mean() * 100, df[HIGH_COST].mean() * 100
    zero24, zero23 = (y24 == 0).mean() * 100, (y23 == 0).mean() * 100

    #KPI cards: value + change (delta) line
    arrow_note = "arrows compare with the same adults in 2023"
    if is_filtered:
        arrow_note += f"; the High-Cost arrow compares with all {N_ALL:,} adults"
    st.caption(f"**2024 healthcare spending for the {n_sel:,} adults selected in the sidebar** "
               f"({arrow_note})")
    m1, m2, m3, m4, m5 = st.columns(5)
    card = {"border": True, "height": "stretch"}
    m1.metric("Adults Selected", f"{n_sel:,}", f"{n_sel / N_ALL:.0%} of all {N_ALL:,}",
              delta_color="off", delta_arrow="off", **card,
              help="Number of surveyed adults who match the sidebar filters (a sample, not scaled "
                   "up to the whole U.S. population).")
    m2.metric("Average (Mean)", fmt_dollars(mean24),
              **delta_args(mean24 - mean23, f"{signed_dollars(mean24 - mean23)} vs. 2023", 0.5),
              **card, help="Average total 2024 healthcare spending (all payers), compared with "
                           "the same adults' 2023 average. A few very large bills pull it up.")
    m3.metric("Typical (Median)", fmt_dollars(med24),
              **delta_args(med24 - med23, f"{signed_dollars(med24 - med23)} vs. 2023", 0.5),
              **card, help="Half of the selected adults spent less than this in 2024.")
    if is_filtered:
        high_delta = delta_args(high_pct - high_pct_all,
                                f"{high_pct - high_pct_all:+.1f} pts vs. all adults", 0.05)
    else:
        high_delta = {"delta": f"at least ${cutoff:,.0f}", "delta_color": "off",
                      "delta_arrow": "off"}
    m4.metric("High-Cost (Top 20%)", fmt_pct(high_pct), **high_delta, **card,
              help=f"Share of adults whose 2024 spending was at least ${cutoff:,.0f}, the cutoff "
                   f"for the top 20% of all {N_ALL:,} adults.")
    m5.metric("Spent $0", fmt_pct(zero24),
              **delta_args(zero24 - zero23, f"{zero24 - zero23:+.1f} pts vs. 2023", 0.05,
                           inverse=False), **card,
              help="Share of selected adults with no healthcare spending in 2024, compared "
                   "with the share at $0 in 2023.")

    #models are loaded once: the Overview findings and the Predictive Models tab both use them
    bundle, model_note = get_models()
    typical = typical_answers(df, bundle["questions"]) if bundle is not None else {}

    #headline numbers (full sample + notebook results) shared by the Overview and the models tab
    y_all = df[OUTCOME].to_numpy(dtype=float)
    ranked_all = np.sort(y_all)[::-1]
    share_top10 = ranked_all[: len(ranked_all) // 10].sum() / ranked_all.sum() * 100
    share_zero = float(np.mean(y_all == 0) * 100)
    best_with = model_r2("All 137 predictors, gradient boosting")
    best_no_bills = model_r2("All 123 predictors, gradient boosting")
    ridge_123 = model_r2("All 123 predictors, ridge")
    last_only = model_r2("Last year's spending only")
    app_r2 = model_r2(APP_MODEL)
    clf = next(row for row in CLASSIFIER_LOG if row[0] == BEST_CLASSIFIER)
    rule = next(row for row in CLASSIFIER_LOG if row[0] == SIMPLE_RULE)
    cv_scores = [0.531, 0.539]
    high_rate = float(df[HIGH_COST].mean())  #0.20 by construction
    clf_flagged, rule_flagged = (row[3] * high_rate / row[5] for row in (clf, rule))
    if bundle is not None:
        p_med = bundle["persona_summary"][summary_col(bundle["persona_summary"], "median")]
        persona_gap = float(p_med.max() / p_med.min()) if p_med.min() > 0 else np.nan
        unins_effect = answer_effect(bundle, typical, "insurance", "UNINSURED", "ANY PRIVATE")
    else:
        persona_gap = unins_effect = np.nan

    #[8]tabs
    tab_overview, tab_explore, tab_models, tab_rank, tab_two, tab_cond, tab_profile = st.tabs([
        "🏠 Project Overview", "🔍 Variable Explorer", "🔮 Predictive Models",
        "📊 Strongest Associations", "🧩 Variable Interactions", "🩺 Conditions",
        "👤 Look Up a Profile",
    ])

    #[8]Project overview: the problem, the data, how we built it, spending at a glance, findings
    with tab_overview:
        left, right = st.columns((1.25, 1), gap="large")
        with left:
            st.markdown("#### 🎯 The Problem")
            st.markdown(
                f"Healthcare spending is very uneven. In our sample, the **top 10% of adults account "
                f"for {share_top10:.0f}% of all 2024 spending**, while **{share_zero:.0f}% spent "
                "nothing at all**. Insurers, hospitals and public programs need to know ahead of time "
                "who is likely to need expensive care, to plan budgets and reach people early. But "
                "most people never see their own total bill.")
            st.markdown(
                "**Our Research Questions**\n"
                "1. How accurately can we predict an adult's total 2024 healthcare spending from what "
                "we know about them in 2023?\n"
                "2. Which types of information matter most: past spending, health conditions, health "
                "status, engagement with care, or demographics?\n"
                "3. Can we still predict well **without last year's bills**, using only questions a "
                "person could answer about themselves?")
        with right:
            st.markdown("#### About The Data")
            with st.container(border=True):
                st.markdown(
                    "**MEPS HC-257 (Panel 28)** is a national survey that followed the same "
                    "people through 2023 and 2024. One row per person: demographics, insurance, health, "
                    "doctor visits and every dollar spent. "
                    "It is a free, trusted federal survey from AHRQ (the Agency for "
                    "Healthcare Research and Quality), and one of the few public sources that tracks "
                    "the same adults' health and full medical bills (all payers) across two years. "
                    "That lets us use 2023 answers to predict 2024 spending.")
                n_types = len([b for b in VARS_BY_BLOCK if b != "other"])
                d1, d2, d3 = st.columns((0.85, 0.85, 1.4))
                d1.metric("Adults (18+)", f"{N_ALL:,}")
                d2.metric("Predictors", f"{len(registry)}",
                          help="2023 variables used to predict 2024 spending. See the Data "
                               "Dictionary at the bottom of the page.")
                d3.metric("Types of Information", f"{n_types}",
                          help=" · ".join(f"{BLOCKS[b]['label']}: {len(v)}"
                                          for b, v in VARS_BY_BLOCK.items()))
        #[7] spending-at-a-glance charts
        st.markdown("#### 📊 2024 Spending at a Glance")
        st.caption("These three charts follow the sidebar filters.")
        g1, g2, g3 = st.columns(3)
        show_chart(g1, fig_spending_bands(bsel["band_2024"], y24), key="g1_bands")
        show_chart(g2, fig_concentration(y24), key="g2_concentration")
        show_chart(g3, fig_prior_vs_next(sel, bsel["band_2023"], min_n), key="g3_prior")

        st.markdown("#### 💡 Findings")
        f1, f2, f3, f4 = st.columns(4)
        off = {"delta_color": "off", "delta_arrow": "off", **card}
        f1.metric("Best Model Explains", f"{best_with:.0%}", f"vs. {last_only:.0%} from last year's bill",
                  help=f"Share of the differences in 2024 spending explained by gradient boosting with "
                       f"all 137 predictors, tested on {N_TEST:,} adults it never saw (test R² "
                       f"{best_with:.3f} on the log scale; about {BEST_DOLLAR_R2:.0%} measured in plain "
                       f"dollars). Last year's spending alone: {last_only:.3f}.", **off)
        f2.metric("11 Questions Model", f"{app_r2:.0%}", "of differences explained",
                  help=f"Ridge regression on 11 questions a person can answer, without "
                       f"2023 spending or visit counts (test R² {app_r2:.3f}). This powers the cost "
                       "estimate in the Predictive Models tab.", **off)
        clf_help = (f"{BEST_CLASSIFIER} catches {clf[3]:.0%} of next year's top-20% spenders by "
                    f"flagging about {clf_flagged:.0%} of adults (anyone with at least a 20% predicted "
                    f"chance); {clf[5]:.0%} of those flagged really were high-cost. The rule 'flag "
                    f"last year's top 20%' flags about {rule_flagged:.0%} and catches {rule[3]:.0%} "
                    f"({rule[5]:.0%} of those flagged were high-cost). Overall ranking quality (AUC, "
                    f"1.00 = perfect, 0.50 = coin flip): {clf[2]:.2f} vs. {rule[2]:.2f}.")
        f3.metric("High-Cost Adults Caught", f"{clf[3]:.0%}", f"vs. {rule[3]:.0%} with a simple rule",
                  help=clf_help, **off)
        f4.metric("Persona Spending Gap",
                  f"{persona_gap:.0f}×" if np.isfinite(persona_gap) else "–",
                  "costliest vs. healthiest", help="Median 2024 spending of the costliest health "
                                                   "persona divided by that of the healthiest one.",
                  **off)
        st.caption(f"'Explains' is the share of the person-to-person differences in 2024 spending a "
                   f"model accounts for (R², on a log scale), checked on {N_TEST:,} adults. "
                   f" 0% means guessing the average for everyone, 100% means perfect.")

    #[8]Variable explorer (the effect of ONE variable on 2024 spending)
    with tab_explore:
        st.markdown("#### How Does 2024 Spending Differ Across Groups of One 2023 Variable?")
        blocks_available = list(VARS_BY_BLOCK)
        c1, c2 = st.columns((1, 2))
        block = c1.selectbox(
            "Type of Information", blocks_available,
            index=blocks_available.index(DEFAULT_EXPLORER[0])
            if DEFAULT_EXPLORER[0] in blocks_available else 0,
            format_func=lambda b: BLOCKS[b]["label"], key="ex_block",
            help="The same six types of information (predictor blocks) used in the models.")
        options = VARS_BY_BLOCK[block]
        default_var = DEFAULT_EXPLORER[1] if DEFAULT_EXPLORER[1] in options else options[0]
        var = c2.selectbox("Variable", options, index=options.index(default_var),
                           format_func=lambda v: registry[v]["label"],
                           key=f"ex_var_{block}")  #one choice 
        spec = registry[var]
        grp = gsel[var]
        pct_missing = float((grp == MISSING).mean() * 100)
        st.caption(f"**{spec['label']}**: {spec['desc']}  ·  "
                   f"{pct_missing:.1f}% missing in selection")

        summary, overall = group_summary(sel, grp, stat, min_n, show_missing)
        shown = summary[~summary["small"]] if not summary.empty else summary

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Groups Shown", f"{len(shown)} of {len(summary)}", border=True, height="stretch",
                  help=f"Groups with fewer than {min_n} adults are hidden from the charts.")
        real = shown[shown["group"] != MISSING] if not shown.empty else shown
        if len(real) >= 2:
            top_g, bottom_g = real.loc[real["value"].idxmax()], real.loc[real["value"].idxmin()]
            if STATS[stat]["unit"] == "$":
                gap = (f"{top_g['value'] / bottom_g['value']:.1f}×" if bottom_g["value"] > 0
                       else "n/a (lowest group is $0)")
            else:
                gap = f"{top_g['value'] - bottom_g['value']:.1f} pts"
            k2.metric("Highest vs. Lowest Group", gap,
                      f"{top_g['group']} vs. {bottom_g['group']}", delta_color="off",
                      delta_arrow="off", border=True, height="stretch",
                      help=f"Compares {STATS[stat]['label'].lower()} between the highest and "
                           "lowest group shown (not counting 'Missing').")
        else:
            k2.metric("Highest vs. Lowest Group", "–", border=True, height="stretch")
        assoc_all = association_table(data["assoc_x"][mask], data["assoc_meta"],
                                      sel[OUTCOME_LOG], min_n)
        var_assoc = assoc_all[assoc_all["variable"] == var]
        if var_assoc.empty:
            k3.metric("Link With 2024 Spending", "–", border=True, height="stretch")
        else:
            best = var_assoc.iloc[0]  #already sorted by |r|
            level = best.name.split("=", 1)[1] if "=" in best.name else None
            k3.metric("Link With 2024 Spending", f"{best['r']:+.2f}",
                      strength_word(best['r']) + " link" + (f" · {level}" if level else ""),
                      delta_color="off", delta_arrow="off", border=True, height="stretch",
                      help="Correlation (Pearson r) with log 2024 spending, from -1 to +1. Plus = "
                           "higher values go with higher spending; 0 = no link. For categories, "
                           "each level is compared with all other levels, and the level shown is "
                           "the one with the strongest link. A pattern, not a cause.")
        k4.metric("Missing / Not Asked", fmt_pct(pct_missing), border=True, height="stretch",
                  help="Share of the selection with no answer for this variable.")
        left, right = st.columns((1.15, 1))
        show_chart(left, fig_group_stat(summary, stat, overall, show_ci, min_n),
                   key="ex_stat_chart")
        show_chart(right, fig_group_composition(grp, bsel["band_detail"],
                                                shown["group"].astype(str).tolist()
                                                if not shown.empty else []),
                   key="ex_comp_chart")
        st.caption("**Red** = clearly above all selected adults; **Blue** = clearly below; "
                   "**Gray** = not clearly different (its 95% confidence range overlaps the dashed "
                   "line). Ranges come from re-sampling the data for dollar measures and the "
                   "Wilson interval for percentages.")
        if not summary.empty:
            with st.expander(f"Group Summary Table: {spec['label']}"):
                show_chart(st, table_group_summary(summary, stat, f"{spec['label']}: Group Summary"),
                           key="ex_table")
                st.download_button("Download the Table (CSV)",
                                   data=summary.drop(columns=["value"]).to_csv(index=False),
                                   file_name=f"group_summary_{var}.csv", mime="text/csv",
                                   on_click="ignore", key="dl_group_summary")

    #[8] Strongest associations across ALL variables
    with tab_rank:
        st.markdown("#### Which 2023 Variables Move Most Closely with 2024 Spending?")
        c1, c2, c3 = st.columns((1, 2.2, 1))  #wide middle: the six type chips wrap onto ~3 rows
        top_n = c1.slider("Number of Variables", 5, 40, DEFAULT_TOP_N, key="rank_n")
        blocks_in = c2.multiselect("Types of Information to Include", blocks_available,
                                   default=blocks_available, format_func=lambda b: BLOCKS[b]["label"],
                                   key="rank_blocks", wrap=True)
        highlight_options = [""] + blocks_available
        highlight = c3.selectbox(
            "Highlight One Type of Information", highlight_options,
            index=highlight_options.index(DEFAULT_HIGHLIGHT)
            if DEFAULT_HIGHLIGHT in highlight_options else 0,
            format_func=lambda b: BLOCKS[b]["label"] if b else "(none)", key="rank_highlight")
        ranked = assoc_all[assoc_all["block"].isin(blocks_in)]
        left, right = st.columns((2.4, 1))
        show_chart(left, fig_associations(ranked.head(top_n), highlight), key="rank_chart")
        with right:
            st.markdown("**How to Read This Chart**")
            st.caption("Each bar is a correlation (r) between one 2023 variable and 2024 spending, "
                       "from -1 to +1. Longer bars to the right mean higher values go with higher "
                       "2024 spending. Bars to the left mean lower spending. Rough guide: 0.1 weak, 0.3 moderate, 0.5+ strong.")
            st.caption("Spending is compared by a log scale, the scale our models use. 2023 dollars and visit "
                       "counts are logged too, and each category level is compared with all other "
                       "levels. Yes/No items need at least the sidebar minimum of adults on each side.")
            st.caption("Many patterns overlap with prior "
                       "spending, so they do not show how much a model relies on each one. "
                       "The Predictive Models tab shows which variables the best model actually uses." )
        st.markdown("**Strongest Single Variable in Each Type of Information**")
        best_per_block = ranked.groupby("block", sort=False).head(1)
        st.dataframe(
            pd.DataFrame({"Type of Information": [BLOCKS[b]["label"] for b in best_per_block["block"]],
                          "Strongest Variable": best_per_block["label"].to_numpy(),
                          "Correlation (r)": best_per_block["r"].to_numpy(),
                          "Strength": best_per_block["abs_r"].to_numpy()}),
            hide_index=True,
            column_config={
                "Type of Information": st.column_config.TextColumn(width="medium"),
                "Strongest Variable": st.column_config.TextColumn(width="large"),
                "Correlation (r)": st.column_config.NumberColumn(format="%+.2f", width="small"),
                "Strength": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=1.0, format="%.2f", width="medium",
                    help="Size of the correlation, ignoring direction (0 = none, 1 = perfect)."),
            })
        with st.expander("Full Ranked Table"):
            st.dataframe(
                ranked.assign(block=[BLOCKS[b]["label"] for b in ranked["block"]])
                [["label", "block", "r", "n"]]
                .rename(columns={"label": "Variable / Level", "block": "Type of Information",
                                 "n": "Adults With Data"}),
                hide_index=True,
                column_config={"r": st.column_config.NumberColumn("Correlation (r)", format="%+.3f")})

    #[8] Two variables at once (interaction heatmap)
    with tab_two:
        st.markdown("#### How Do Two Variables Interact?")
        ordered_vars = [v for b in blocks_available for v in VARS_BY_BLOCK[b]]

        def var_label(v: str) -> str:
            return f"{BLOCKS[registry[v]['block']]['short']} · {registry[v]['label']}"

        c1, c2 = st.columns(2)
        row_default = DEFAULT_HEATMAP[0] if DEFAULT_HEATMAP[0] in registry else ordered_vars[0]
        col_default = DEFAULT_HEATMAP[1] if DEFAULT_HEATMAP[1] in registry else ordered_vars[1]
        row_var = c1.selectbox("Rows", ordered_vars, index=ordered_vars.index(row_default),
                               format_func=var_label, key="hm_row")
        col_var = c2.selectbox("Columns", ordered_vars, index=ordered_vars.index(col_default),
                               format_func=var_label, key="hm_col")
        if row_var == col_var:
            st.info("Pick two different variables.")
        else:
            val, cnt = two_way_summary(sel, gsel[row_var], gsel[col_var], stat, show_missing)
            show_chart(st, fig_heatmap(val, cnt, stat, min_n, registry[row_var]["label"],
                                       registry[col_var]["label"]), key="hm_chart")
            shade = "Darker" if current_theme() == "light" else "Brighter"
            st.caption(f"{shade} cells = higher {STATS[stat]['label'].lower()}. Read across a row "
                       "to see whether the column variable changes spending within the same row "
                       f"group. Cells with fewer than {min_n} adults are blank. Hover over a cell to see "
                       "how many adults it contains.")

    #[8] Conditions
    with tab_cond:
        st.markdown("#### Which Conditions Go With Higher 2024 Spending?")
        sources = {
            "Self-Reported Diagnoses": [v for v in registry if v.startswith("dx_")],
            "Detailed Condition Categories (CCSR)": [v for v in registry if v.startswith("ccsr_")],
            "Body Systems": [v for v in registry if v.startswith("n_cond_")],
        }
        c1, c2 = st.columns((2, 1))
        with c1:
            source = st.segmented_control("Condition List", list(sources),
                                          default=list(sources)[0], required=True,
                                          key="cond_source")
        items = []
        for v in sources[source or list(sources)[0]]:
            raw = pd.to_numeric(sel[v], errors="coerce").to_numpy(dtype=float)
            if v.startswith("n_cond_"):  #any condition recorded in that body system
                raw = np.where(np.isnan(raw), np.nan, (raw > 0).astype(float))
                label = BODY_SYSTEMS.get(v.removeprefix("n_cond_"), v)
            else:
                label = registry[v]["label"].removeprefix("Ever diagnosed: ")
                label = label[:1].upper() + label[1:]
            items.append((v, label, raw))
        cond = condition_summary(sel, items, stat, min_n)
        overall_value = stat_value(sel[OUTCOME].to_numpy(dtype=float),
                                   sel[HIGH_COST].to_numpy(dtype=float), stat)
        n_charted = int((~cond["small"]).sum()) if not cond.empty else 0
        if n_charted > 1:  
            top_cond = c2.slider("Conditions Shown", 1, n_charted, min(n_charted, 20),
                                 key=f"cond_top_{source}",
                                 help="Highest values first. Conditions with fewer adults than "
                                      "the sidebar minimum are left out of the chart (but are "
                                      "listed in the table).")
        else:
            top_cond = 1
        show_chart(st, fig_conditions(cond, stat, overall_value, min_n, top_cond),
                   key="cond_chart")
        if not cond.empty:
            money = STATS[stat]["unit"] == "$"
            value_format = "$%,d" if money else "%.1f%%"
            table = cond.sort_values("value", ascending=False)
            if money:  #whole dollars, still numbers (so the columns sort correctly)
                table = table.assign(value=table["value"].round(),
                                     value_without=table["value_without"].round())
            st.dataframe(
                table[["label", "prevalence", "n_with", "value", "value_without", "ratio"]],
                hide_index=True, height=min(35 * (len(table) + 1) + 3, 600),
                column_config={
                    "label": st.column_config.TextColumn("Condition", width="large"),
                    "prevalence": st.column_config.ProgressColumn(
                        "Share Who Have It", min_value=0.0, max_value=100.0, format="%.1f%%"),
                    "n_with": st.column_config.NumberColumn("Adults With It", format="%,d"),
                    "value": st.column_config.NumberColumn(f"{STATS[stat]['short']} With",
                                                           format=value_format),
                    "value_without": st.column_config.NumberColumn(
                        f"{STATS[stat]['short']} Without", format=value_format),
                    "ratio": st.column_config.NumberColumn(
                        "Times Higher With It", format="%.2f×",
                        help="The value for adults with the condition divided by the value for "
                             "adults without it."),
                })
        st.caption("Chart and table are sorted by the value for adults WITH each condition. "
                   "Self-reported diagnoses were asked of every adult. Detailed condition "
                   "categories (CCSR) and body systems are recorded mostly when a condition "
                   "comes up at a medical visit, so they partly measure whether someone used care "
                   "in 2023. Codes ending in 000 are rare conditions that MEPS masks for "
                   "confidentiality.")

    #[8]Find similar adults 
    with tab_profile:
        st.markdown("#### What Did 2024 Spending Look Like for Adults Like This?")
        st.caption(f"Pick a profile and press the button. This looks up real adults in the full "
                   f"sample of {N_ALL:,} who match every choice exactly (the "
                   "sidebar filters are ignored here).")
        profile_fields = [(col, label) for col, label in PROFILE_FIELDS if col in groups]
        with st.form("profile_form", border=True):
            form_cols = st.columns(3)
            profile = {}
            for i, (col, label) in enumerate(profile_fields):
                profile[col] = form_cols[i % 3].selectbox(
                    label, ["Any"] + filter_options(col), key=f"pf_{col}")
            st.form_submit_button("Find Similar Adults", type="primary")
        match = pd.Series(True, index=df.index)
        for col, choice in profile.items():
            if choice != "Any":
                match &= groups[col] == choice
        matched = df[match]
        if all(choice == "Any" for choice in profile.values()):
            st.info("Choose at least one characteristic above, then press **Find Similar Adults**.")
        elif matched.empty:
            st.warning("No adults in the sample match this profile. Set a field back to "
                       "'Any' to widen it.")
        else:
            if len(matched) < DEFAULT_MIN_N:
                st.warning(f"Only {len(matched)} adults match.")
            p1, p2, p3, p4 = st.columns(4)
            card = {"border": True, "height": "stretch"}
            med_diff = matched[OUTCOME].median() - df[OUTCOME].median()
            mean_diff = matched[OUTCOME].mean() - df[OUTCOME].mean()
            high_diff = matched[HIGH_COST].mean() * 100 - high_pct_all
            p1.metric("Matching Adults", f"{len(matched):,}", f"{len(matched) / N_ALL:.1%} of all",
                      delta_color="off", delta_arrow="off", **card)
            p2.metric("Median 2024 Spending", fmt_dollars(matched[OUTCOME].median()),
                      **delta_args(med_diff, f"{signed_dollars(med_diff)} vs. everyone", 0.5),
                      **card)
            p3.metric("Mean 2024 Spending", fmt_dollars(matched[OUTCOME].mean()),
                      **delta_args(mean_diff, f"{signed_dollars(mean_diff)} vs. everyone", 0.5),
                      **card)
            p4.metric("High-Cost (Top 20%)", fmt_pct(matched[HIGH_COST].mean() * 100),
                      **delta_args(high_diff, f"{high_diff:+.1f} pts vs. everyone", 0.05), **card)
            show_chart(st, fig_profile_bands(bands.loc[match, "band_detail"],
                                             bands["band_detail"]), key="profile_chart")

    #[8]Predictive models: notebook results, the persona clustering, and one person's cost estimate
    with tab_models:
        st.markdown("#### Can We Predict Next Year's Healthcare Spending?")
        st.caption(f"Every score below comes from a model built on {N_TRAIN:,} adults and then tested "
                   f"on {N_TEST:,} other adults it had never seen, so the scores show how it would do "
                   "on new people. After testing, the two models behind the cost estimate (ridge and "
                   f"the 40 most similar adults) were rebuilt on all {N_ALL:,} adults, a standard final "
                   "step. The sidebar filters do not apply to this tab.")
        sub_results, sub_personas, sub_cost = st.tabs([
            "📈 Model Results", "🧩 Health Personas", "💵 Estimate Your 2024 Cost"])

        with sub_results:
            off = {"delta_color": "off", "delta_arrow": "off", "border": True, "height": "stretch"}
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Best Model, With Bills", f"{best_with:.0%}", "gradient boosting", **off,
                      help=f"Gradient boosting with all 137 predictors, including 2023 spending and "
                           f"visits, explains {best_with:.1%} of the differences in 2024 spending "
                           f"(test R² {best_with:.3f} on the log scale; about {BEST_DOLLAR_R2:.0%} "
                           "measured in plain dollars).")
            r2.metric("Best Model, Without Bills", f"{best_no_bills:.0%}", "gradient boosting", **off,
                      help=f"Gradient boosting with the 123 predictors left after removing the 14 "
                           f"columns of 2023 spending and visit counts (test R² {best_no_bills:.3f}).")
            r3.metric("11 Questions", f"{app_r2:.0%}", "ridge regression", **off,
                      help=f"Ridge regression on 11 everyday questions, with no race/ethnicity and no "
                           f"bills (test R² {app_r2:.3f}). It powers the cost estimate in this tab.")
            r4.metric("High-Cost Adults Caught", f"{clf[3]:.0%}",
                      f"vs. {rule[3]:.0%} with a simple rule", **off, help=clf_help)
            st.info(
                "**How to read these scores.** Each percentage is the share of the differences in "
                "people's 2024 spending that a model explains (R²). **0%** "
                "means the model does no better than guessing the average for everyone, and **100%** "
                "would mean perfect predictions. Scores are measured on a log scale. Healthcare spending is hard to predict, because accidents, new "
                "diagnoses and hospital stays often come without warning.", icon=":material/lightbulb:")
            show_chart(st, fig_model_leaderboard(), key="model_leaderboard_chart")
            st.caption(f"★ = best model in its group. **Bold** = the model behind this app's cost "
                       f"estimate.")

            left, right = st.columns((1.1, 1), gap="large")
            show_chart(left, fig_block_shares(), key="block_shares_chart")
            left.caption(f"Shares come from ridge regression, which scored about the same as gradient "
                         f"boosting in cross-validation ({min(cv_scores):.0%} to {max(cv_scores):.0%}). "
                         "Each type's share is its average gain over every order of adding the six "
                         "types, so the shares add up to 100%. Hover over a bar to see how much that "
                         "type explains on its own.")
            with right:
                gap = max(abs(cv - t) for *_, cv, t, _ in EXPERIMENT_LOG
                          if cv is not None and t is not None)
                st.markdown("##### Which Model Won")
                st.markdown(
                    f"- **Gradient boosting** adds up many small "
                    f"decision trees and scored {best_with:.0%} with last year's bills and "
                    f"{best_no_bills:.0%} without them. In cross-validation (train on four-fifths "
                    "of the training adults, score on the last fifth, five times over), every "
                    f"model with all 137 predictors scored between {min(cv_scores):.0%} and "
                    f"{max(cv_scores):.0%}.\n"
                    f"- Past spending and visits account for "
                    f"{BLOCK_SHARES['prior_use']:.0f}% of what ridge with all 137 predictors "
                    f"explains. Removing all bills drops accuracy only from {best_with:.0%} to "
                    f"{best_no_bills:.0%}, because conditions, age and insurance carry much of the "
                    "same signal.\n"
                    f"- **The app uses ridge regression on 11 questions.** Ridge is a linear "
                    "regression with a penalty that pulls every effect toward zero, so overlapping "
                    f"answers do not produce wild estimates. It explains {app_r2:.0%}, close to the "
                    f"{ridge_123:.0%} from ridge with all 123 no-bills predictors. Unlike a tree "
                    "model, ridge gives each answer a clear effect, which is how the cost tab can "
                    "show what moves your estimate.\n"
                    "- **No sign of overfitting** (memorizing the training adults instead of "
                    "learning patterns that carry over). Scores on the unseen test adults were "
                    f"within {gap * 100:.1f} percentage points of the cross-validation scores.")

        if bundle is None:
            for sub in (sub_personas, sub_cost):
                sub.warning(model_note)
        else:
            #nearest of the six personas
            with sub_personas:
                if model_note:
                    st.caption(model_note)
                st.markdown("##### 🧩 Health Personas: Grouping Adults by Their Health")
                st.caption(
                    f"An unsupervised model (no spending data used) sorts adults into {N_PERSONAS} "
                    "health personas from 21 questions about diagnoses, self-rated health and "
                    "limitations. Step 1 (PCA) boils the 21 answers down to a few summary scores. "
                    "Step 2 (K-means) groups adults with similar scores.")
                left, right = st.columns(2)
                show_chart(left, fig_pca_variance(bundle), key="pca_variance_chart")
                show_chart(right, fig_silhouette(), key="silhouette_chart")
                k_lo, k_hi = min(K_SENSITIVITY.values()), max(K_SENSITIVITY.values())
                st.caption(
                    f"**Why {N_PERSONAS} personas?** Two personas had the highest silhouette score, "
                    "but they only split adults into 'healthy' and 'not healthy'. With five, lung "
                    "disease merged into heart disease; with seven, a small mild asthma/bronchitis "
                    "group split off. Six gave clear, distinct groups.")
                st.markdown(
                    "**Did personas help predict spending?** We tested them: a ridge regression using "
                    "a person's persona plus 23 background questions (age, insurance, regular doctor "
                    "and so on) explains "
                    f"{model_r2('Health persona + 23 background questions'):.0%} of the differences in "
                    f"2024 spending for adults it never saw ({k_lo:.0%} to {k_hi:.0%} in "
                    "cross-validation with 4 to 8 personas, so the number of personas barely "
                    f"matters). That is less than the {app_r2:.0%} from the 11-question model, and its "
                    "background questions include race/ethnicity, so the cost estimate uses the 11 "
                    "questions instead. We keep the personas because they show in plain terms which "
                    "groups cost the most.")
                st.divider()
                st.markdown("##### 🩺 Try It: Which Persona Are You Closest To?")
                with st.form("persona_form"):
                    st.markdown("**Has a doctor ever told you that you have...**")
                    dx_cols = st.columns(2)
                    profile_answers = {col: float(dx_cols[i % 2].checkbox(label, key=f"hp_{col}"))
                                       for i, (col, label) in enumerate(PROFILE_DIAGNOSES.items())}
                    st.markdown("**How would you rate your...**")
                    rating_cols = st.columns(2)
                    for i, (col, label) in enumerate(PROFILE_RATINGS.items()):
                        profile_answers[col] = float(rating_cols[i].select_slider(
                            label, options=list(HEALTH_5), value=2, format_func=HEALTH_5.get,
                            key=f"hp_{col}"))
                    st.markdown("**Because of your health, do you...**")
                    for col, label in PROFILE_LIMITS.items():
                        profile_answers[col] = float(st.checkbox(label, key=f"hp_{col}"))
                    st.caption("Limitations are defined using MEPS survey criteria.")
                    st.form_submit_button("Find My Persona", type="primary")
                #MEPS's any_limitation is always "yes" when ADL help, IADL help or a walking limit is
                profile_answers["any_limitation"] = max(
                    profile_answers[c] for c in ("any_limitation", "adl_help", "iadl_help", "walk_limit"))

                persona = find_persona(bundle, profile_answers)
                best = persona["persona"]
                name, icon, desc = persona_label(best)
                p_summary = bundle["persona_summary"]
                in_summary = best in p_summary.index
                st.markdown(f"#### Your Closest Health Persona: {icon} {name}")
                st.caption(desc)
                r2, r3, r4 = st.columns(3)
                card = {"border": True, "height": "stretch"}
                r2.metric("Match Strength", f"{persona['match'][best]:.0%}", **card,
                          help="How close your answers are to this persona compared with the other "
                               "five (the six shares add to 100%). Not a probability.")
                r3.metric("Median 2024 Spending",
                          fmt_dollars(p_summary.loc[best, summary_col(p_summary, "median")])
                          if in_summary else "–", **card,
                          help="Half of the survey adults in this persona spent less than this in "
                               "2024 and half spent more (all payers).")
                r4.metric("Top-20% Spenders",
                          f"{p_summary.loc[best, summary_col(p_summary, 'top')]:.0%}"
                          if in_summary else "–", **card,
                          help="Share of this persona's adults whose 2024 spending was in the top 20%.")
                space = persona_space(bundle, df, (MODEL_PATH.stat().st_mtime,
                                                   DATA_PATH.stat().st_mtime))
                left, right = st.columns((1, 1.4))
                show_chart(left, fig_persona_spending(p_summary, best), key="persona_spending_chart")
                show_chart(right, fig_persona_map(space, p_summary, persona["pcs"], best),
                           key="persona_map_chart")
                st.caption(f"**Map:** each gray dot is an adult in the survey. The larger dots are the "
                           "centers of the six personas (bigger = more adults), with your persona's "
                           "center highlighted. The map shows the two summary scores that hold the most "
                           f"variation ({space['pc12_share']:.0%} of it). Farther right means more "
                           "illness and limitations, up means heart disease, and down means needing "
                           "help with daily activities.")
                with st.expander("How Close Are You to Each Persona?"):
                    show_chart(st, fig_persona_match(persona["match"], best),
                               key="persona_match_chart")
                st.markdown("**The Six Health Personas** (cheapest to most expensive)")
                st.dataframe(persona_table(p_summary, best), hide_index=True,
                             column_config={
                                 **{col: st.column_config.NumberColumn(format=fmt, help=tip)
                                    for col, (fmt, tip) in PERSONA_TABLE_FORMATS.items()},
                                 "Persona": st.column_config.TextColumn(width=175),
                                 TRAITS_COL: st.column_config.TextColumn(width=320),
                             })

            #Short questionnaire and 2024 cost in dollars with the 40 most similar adults for the range
            with sub_cost:
                if model_note:
                    st.caption(model_note)
                st.markdown("##### 💵 Estimate Your 2024 Healthcare Cost From 11 Questions")
                st.caption(f"**Ridge regression** turns your answers into "
                           f"one estimate ({app_r2:.0%} of differences explained. **K-nearest neighbors** finds the 40 survey adults whose answers "
                           "are most like yours and shows what they actually spent. The form starts "
                           "at a typical adult's answers. To change any answer press **Estimate My "
                           "2024 Cost**.")

                def pick(container, col: str, widget: str):
                    #one widget for a categorical question starting at the typical answer
                    options = model_options(bundle, col)
                    index = options.index(typical[col]) if typical[col] in options else 0
                    label = COST_QUESTIONS[col][0]
                    fmt = lambda v: answer_text(col, v)
                    if widget == "radio":
                        return container.radio(label, options, index=index, format_func=fmt,
                                               horizontal=True, key=f"cq_{col}")
                    return container.selectbox(label, options, index=index, format_func=fmt,
                                               key=f"cq_{col}")

                def yes_no(container, col: str) -> float:
                    choice = container.radio(COST_QUESTIONS[col][0], ["Yes", "No"],
                                             index=0 if typical[col] == 1 else 1, horizontal=True,
                                             key=f"cq_{col}")
                    return 1.0 if choice == "Yes" else 0.0

                with st.form("cost_form"):
                    a1, a2, a3 = st.columns(3)
                    cost_answers = {
                        "age": float(a1.slider(COST_QUESTIONS["age"][0], 18, 85, int(typical["age"]),
                                               key="cq_age")),
                        "sex": pick(a2, "sex", "radio"),
                        "region": pick(a3, "region", "select"),
                    }
                    b1, b2, b3 = st.columns(3)
                    cost_answers["insurance"] = pick(b1, "insurance", "select")
                    cost_answers["education"] = pick(b2, "education", "select")
                    cost_answers["poverty_pct"] = float(b3.number_input(
                        COST_QUESTIONS["poverty_pct"][0], min_value=0, max_value=3300,
                        value=int(typical["poverty_pct"]), step=25, key="cq_poverty_pct",
                        help="100% = income at the federal poverty line; 200% = twice that. For "
                             "example, 200% is roughly \\$31,000 a year for one person or \\$62,000 for a "
                             "family of four (2023 Census poverty thresholds, which MEPS uses). MEPS "
                             "groups: under 100% poor, 100-124% near poor, 125-199% low, 200-399% "
                             "middle, 400%+ high income."))
                    c1, c2, c3 = st.columns(3)
                    cost_answers["n_conditions"] = float(c1.number_input(
                        COST_QUESTIONS["n_conditions"][0], min_value=0, max_value=40,
                        value=int(typical["n_conditions"]), step=1, key="cq_n_conditions",
                        help="In MEPS this counts the distinct conditions recorded for a person in a "
                             "year. The median adult has 3; 90% have 10 or fewer."))
                    cost_answers["dx_diabetes"] = yes_no(c2, "dx_diabetes")
                    cost_answers["any_limitation"] = yes_no(c3, "any_limitation")
                    d1, d2, _ = st.columns(3)
                    cost_answers["routine_checkup"] = yes_no(d1, "routine_checkup")
                    cost_answers["has_usual_source"] = yes_no(d2, "has_usual_source")
                    st.form_submit_button("Estimate My 2024 Cost", type="primary")

                est = estimate_cost(bundle, cost_answers)
                pieces, typical_log, _ = cost_drivers(bundle, cost_answers, typical)
                st.markdown("#### Your Estimated Total 2024 Healthcare Spending: "
                            f"{fmt_estimate(est['ridge'])}")
                st.caption("A typical value for adults with answers like yours. 'Total' means "
                           "everything paid by insurance, government programs and people "
                           "themselves combined.")
                note_slot = st.container()
                if est["ridge"] > df[OUTCOME].max():  #very unusual answers push the model past the data
                    note_slot.warning(f"This estimate is higher than any real 2024 total in the data "
                                      f"({fmt_dollars(df[OUTCOME].max())}), so the model is guessing "
                                      "beyond what it has seen. The 40 most similar adults are a better "
                                      "guide here.", icon=":material/warning:")
                elif est["ridge"] > est["high"] or est["ridge"] < est["low"]:
                    note_slot.info(f"Your estimate is {'above' if est['ridge'] > est['high'] else 'below'}"
                                   " what most of your 40 most similar adults spent. The formula and "
                                   "these adults disagree for answers like yours, so their spending in "
                                   "the chart below is the better guide.", icon=":material/info:")
                st.caption(similar_adults_text(est, cutoff))
                show_chart(st, fig_cost_spectrum(est, df[OUTCOME].to_numpy(dtype=float)),
                           key="cost_spectrum_chart")
                driver_labels = {q: f"{COST_QUESTIONS[q][1]}: {answer_text(q, cost_answers[q])}"
                                 for q in bundle["questions"]}
                typical_items = [f"{COST_QUESTIONS[q][1]}: {answer_text(q, typical[q])}"
                                 for q in COST_QUESTIONS if q in typical]  #form order
                typical_hover = "Estimate for a typical adult:<br>" + "<br>".join(
                    " · ".join(typical_items[i:i + 4]) for i in range(0, len(typical_items), 4))
                drivers_slot = st.container()
                if (pieces.abs() > 1e-6).any():
                    show_chart(drivers_slot, fig_cost_drivers(answer_shares(pieces, typical_log), pieces,
                                                              driver_labels, typical_log, typical_hover),
                               key="cost_drivers_chart")
                    drivers_slot.caption(
                        "Each bar is that answer's share of the gap between a typical adult's estimate "
                        "and yours. Hover a bar to see that answer's effect on its own.  \n**Typical adult:** "
                        + " · ".join(typical_items))
                else:
                    drivers_slot.info("These are a typical adult's answers. Change any answer above and "
                                      "press **Estimate My 2024 Cost** to see what moves your estimate.",
                                      icon=":material/tune:")
                test_r2 = {label: value for label, value, _ in MODEL_TEST_R2}
                ours, all_123 = test_r2["11 questions (your estimate)"], test_r2[ACCURACY_BASELINE]
                with st.expander("How Accurate Is This Estimate?"):
                    show_chart(st, fig_model_accuracy(), key="model_accuracy_chart")
                    st.caption(f"Each bar is the share of the differences in people's 2024 spending "
                               f"that a model explains (R²), scored on {N_TEST:,} adults it never saw. "
                               f"With these 11 questions alone, the model explains {ours * 100:.0f}%, "
                               f"about {ours / all_123:.0%} as much as the {all_123 * 100:.0f}% "
                               "explained with all 123 predictors. See the **Model Results** tab for "
                               "every model we compared.")


#[9]page: footer expanders 
BLOCK_LIST = ", ".join(BLOCKS[b]["label"] for b in BLOCKS if b != "other")
with st.expander("About This Dataset and How to Read the Dashboard"):
    st.markdown(f"""
- **Who Is in the Data?** {N_ALL:,} adults (age 18+ in 2023) in MEPS Panel 28 with a valid 2024
  spending value. Counts are **unweighted** (MEPS survey weights are not applied), so the numbers
  describe this sample, not the whole U.S. population.
- **Predictors** describe each adult in 2023 and are grouped into six types of information:
  {BLOCK_LIST}.
- Many health status, engagement and behavior items come from the 2023
  self-administered questionnaire (SAQ). It went out from late 2023 to early 2024, so a few items
  slightly overlap with 2024. About 31% of adults did not complete the SAQ, and they spent less
  in 2024.
- A 'High-cost spender' is an adult in the top 20% of 2024 spenders, \\${cutoff:,.0f} or more.
- CCSR categories, body systems, and number of conditions are recorded
  mostly when a condition comes up during a medical event, so they partly measure 2023 care use.
  Codes ending in 000 are rare categories that MEPS masks for confidentiality.
- Confidence ranges were created using percentile bootstrap ({N_BOOT} resamples) for means and medians, and
  Wilson intervals for percentages.
- Correlations describe one variable at a time. They are not measures of a predictor's
  importance in the models.
""")
    

with st.expander("Data Dictionary"):
    if data["absent"]:
        st.caption("Registry columns not found in this CSV: " + ", ".join(data["absent"]))
    query = st.text_input("Search", placeholder="e.g. diabetes, SAQ, visits", key="dict_search")
    dictionary = data["dictionary"]
    if query:
        hit = dictionary.apply(
            lambda row: row.astype(str).str.contains(query, case=False, regex=False).any(), axis=1)
        dictionary = dictionary[hit]
    st.dataframe(dictionary, hide_index=True,
                 column_config={"% missing": st.column_config.NumberColumn(format="%.1f%%")})

with st.expander("Download Data"):
    st.caption(f"{n_sel:,} adults currently selected (all columns).")
    st.download_button("Download Filtered Data (CSV)", data=lambda: sel.to_csv(index=False),
                       file_name="meps_filtered.csv", mime="text/csv", on_click="ignore",
                       key="dl_filtered")