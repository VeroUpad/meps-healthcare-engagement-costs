# **No Bills Needed: Predicting 2024 Healthcare Spending Without Last Year's Costs**

### An interactive dashboard to predict next year's health costs using information you may already know about yourself

<a href="https://guess-my-health-bill.streamlit.app/">guess-my-health-bill.streamlit.app</a>

---

## **OVERVIEW:**
*Background and our purpose*

When predicting future healthcare expidenture, *of COURSE* 2023 expenditures and medical utilization (dollar amount, doctor visits, prescriptions etc.) are the strongest predictors of 2024 spending. But we want to see how well we can predict without any of that...

We use data from the The Medical Expidenture Panel Survey (MEPS). The MEPS dataset's totals include what private insurers and Medicare paid. And in the real world, most people only ever monitor their own OUT OF POCKET expenses. But people do know their diagnoses, their insurance, how healthy they feel, and whether they have a regular doctor. So let's work with that.

About MEPS: The Medical Expidenture Panel Survey is a nationally represented survey of the U.S. civilian noninstitutionalized population that follows households across multiple interview rounds to collect detailed info on health status, medical conditions, insurance, healthcare use, and spending. Since it follows individuals over the years, the MEPs is an excellents source to measure how one year's healthcare costs compare to the next. We're utilizing the [MEPS HC-257: MEPS Panel 28 Longitudinal Data File](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-257&prfricon=yes&utm_source=chatgpt.com) from the **2023-2024 period**. We are also utilizing the [2023 Medical Conditions File](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_results.jsp?cboDataYear=All&cboDataTypeY=1%2CHousehold+Full+Year+File&buttonYearandDataType=Search&cboPufNumber=All&SearchTitle=Medical+Conditions) to factor in reported conditions for our models.

---

## **NAVIGATION:**
*Making sense of the files in the repository*

- **costs_conditions_dataset_setup.ipynb** is where we create the cleaned, merged, and standardized version of the original datasets— if columns are renamed, you can locate the original names in the "Variables Selected from main_df" code chunk and cross check with the [MEPS data dictionary](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_codebook.jsp?PUFId=H257&utm_source=chatgpt.com).

- **meps_healthcare_expenditures_v1.csv** is the primary, version 1 of the dataset we will be modeling with– the output from the previous, setup file

- **scratch/preliminary_models.csv** is where we began our modeling process to evaluate how the many different predictors and combinations of them perform when predicting total healthcare costs

- **scratch/production_models.csv** is where we establish our two main models that feed into the dashboard— a health persona clustering model and a questionaire to cost predictor model.  

- **'resources' folder** contains the materials we consulted when doing this project

---

## **AKNOWLEDGEMENTS:**

This tool was created by

**Kruthi Jayendra, Kenzie Lotz, Niecia Say, Veronica Upadhyay**

Dataset attribution: *Agency for Healthcare Research and Quality, Medical Expenditure Panel Survey (MEPS), [2023-2024 Data]*


---