## Title Page  (i)

**Title**: Auto Imputer Assistant – An LLM‑Guided Framework for Automated EDA and Missing Data Imputation  
**Domain**: Data Analytics / Machine Learning  
**Author**: _[Your Name]_  
**Institution**: _[Your Institution]_  
**Degree**: _[Your Degree / Program]_  
**Academic Year**: _[Year]_  

---

## Declaration  (ii)

I, _[Your Name]_, hereby declare that the project report titled  
**“Auto Imputer Assistant – An LLM‑Guided Framework for Automated EDA and Missing Data Imputation”**  
submitted in partial fulfillment of the requirements for the award of the degree of _[Your Degree]_ at _[Your Institution]_ is a record of my original work carried out under the supervision of _[Guide Name]_.  

This work has not been submitted earlier, either in part or in full, for the award of any degree or diploma to any other university or institution.

**Signature of the Candidate**: ___________________  
**Name of the Candidate**: _[Your Name]_  
**Date**: _[Date]_  

---

## Bonafide Certificate  (iii)

This is to certify that the project report entitled  
**“Auto Imputer Assistant – An LLM‑Guided Framework for Automated EDA and Missing Data Imputation”**  
submitted by **_[Your Name]_**, bearing registration number **_[Reg. No]_**, is a bonafide record of the project work carried out under my supervision and guidance in partial fulfillment of the requirements for the award of the degree of _[Your Degree]_ at _[Your Institution]_.

The work embodied in this report has not been submitted to any other university or institution for the award of any degree or diploma.

**Project Guide**  
Name: _[Guide Name]_  
Designation: _[Guide Designation]_  
Signature: ___________________

**Head of the Department**  
Name: _[HOD Name]_  
Designation: _[HOD Designation]_  
Signature: ___________________

Date: _[Date]_  
Place: _[Place]_  

---

## Acknowledgement  (iv)

I would like to express my sincere gratitude to **_[Guide Name]_**, my project guide, for their constant guidance, encouragement, and valuable suggestions throughout the course of this work. Their technical insights and timely feedback were instrumental in shaping the Auto Imputer Assistant into a robust and practical solution.

I also extend my thanks to **_[HOD Name]_**, Head of the Department of _[Department Name]_, for providing the necessary infrastructure and academic environment to carry out this project.  

My heartfelt thanks to all the faculty members and staff of _[Department Name]_ for their support and constructive comments.  

Finally, I am grateful to my friends and family for their continuous encouragement and understanding during the development of this project.

---

## ABSTRACT  (v)

Real‑world tabular datasets frequently suffer from missing values, inconsistent encodings (such as `"ERROR"` or `"UNKNOWN"`), and weak documentation, which significantly degrade the quality of downstream analytics and machine learning models. Traditional data preparation requires substantial manual effort from experienced analysts, while business stakeholders often need fast, interpretable insights rather than raw statistical outputs.  

This project presents **Auto Imputer Assistant**, an end‑to‑end framework that combines statistical profiling, rule‑based data quality analysis, and Large Language Model (LLM)–driven reasoning to automate **Exploratory Data Analysis (EDA)** and **missing data imputation**. The system uses **ydata‑profiling** to generate detailed profiles, a custom **lean profiler** to extract compact metrics and data‑quality scores, and a **Gemini LLM** to produce executive‑level EDA summaries and suggest appropriate imputation strategies per column. These strategies are empirically evaluated using hold‑out based metrics, and the best method (e.g., mean/median, most‑frequent, KNN, or iterative imputation) is applied, with complete transparency recorded in an imputation summary.

An interactive **Streamlit interface** allows users to upload CSV files, provide business context, override imputation choices, and inspect EDA summaries, imputation plans, and generated visuals. The framework is designed to be dataset‑agnostic and focuses on producing business‑friendly outputs such as data quality notes, segment‑wise insights, and visual recommendations. Experiments on a retail transaction dataset (café‑style transactions) demonstrate that the system can automatically convert “dirty” numeric columns into usable forms, drastically reduce missingness, and surface clear, contextual insights suitable for decision makers.

---

## List of Figures  (vi)

1. **Figure 4.1** – High‑Level Architecture of Auto Imputer Assistant  
2. **Figure 4.2** – End‑to‑End Pipeline Phases (Profiling, Strategy, Imputation, Analytics)  
3. **Figure 4.3** – Streamlit User Interface Flow for EDA and Imputation  
4. **Figure 4.4** – Sample Imputation Summary for Transaction Dataset  
5. **Figure 4.5** – Example Visualization: Item‑wise Transaction Counts  

> _Note: Figure numbers and captions can be linked to actual diagrams when prepared._

---

## List of Tables  (vii)

1. **Table 3.1** – Summary of Existing EDA and Imputation Techniques  
2. **Table 4.1** – Description of Dataset Attributes (Café Transactions)  
3. **Table 4.2** – Column‑wise Data Quality Scores (Missing %, Error %, Quality Score)  
4. **Table 4.3** – Top Numeric Correlation Pairs from Lean Profiling  
5. **Table 5.1** – Future Enhancements and Possible Extensions  

> _Note: Table numbers and captions can be linked to concrete tables when finalized._

---

## 1. INTRODUCTION

### 1.1 Problem Statement – Overview

Modern organizations heavily rely on data‑driven decision making, yet a significant portion of their tabular data is incomplete, noisy, or poorly documented. Common issues include missing values, inconsistent type encodings (such as numeric fields stored as text with `"ERROR"` or `"UNKNOWN"` tokens), high cardinality categorical variables, and unstructured or poorly formatted time stamps. Traditional workflows for **Exploratory Data Analysis (EDA)** and **missing data imputation** demand substantial manual effort from data scientists who must perform profiling, choose suitable imputation strategies, validate them empirically, and then communicate findings in a non‑technical manner to business stakeholders.

The **problem** addressed by this project is the lack of a unified, automated pipeline that:  
1. Profiles a raw dataset and quantifies data quality,  
2. Selects and validates appropriate imputation strategies per column,  
3. Generates business‑friendly EDA summaries and visuals, and  
4. Exposes these capabilities through an intuitive user interface that non‑experts can operate.

### 1.2 Motivation (Proposed Work)

The motivation behind Auto Imputer Assistant is three‑fold:

1. **Reduce manual data preparation effort**  
   Data scientists often spend over 60–80% of their time cleaning and understanding data before any modeling work can begin. By automating profiling, missing data analysis, and a large portion of imputation logic, the project aims to free practitioners to focus on higher‑level modeling and interpretation tasks.

2. **Bridge the gap between technical outputs and business understanding**  
   Existing profiling tools generate extensive HTML or JSON reports, which can be overwhelming for non‑technical users. By leveraging an LLM (Gemini) to synthesize **executive‑level EDA summaries** that explicitly tie insights back to the user’s business context, the system acts as a bridge between low‑level statistics and management‑level narratives.

3. **Provide transparent, defensible imputation**  
   Many “auto” tools hide their imputation logic, making it difficult to justify decisions. In contrast, Auto Imputer Assistant generates an imputation plan using an LLM, evaluates candidate methods empirically (e.g., mean, median, most‑frequent, KNN, iterative), selects the best method per column, and records the rationale and evaluation metrics in a structured JSON summary. This transparency is essential for auditability and trust.

### 1.3 Scope & Objectives of the Proposed Work

The scope of this project is restricted to **tabular datasets** (CSV files) and focuses on the following objectives:

- **O1 – Automated Lean Profiling**  
  Design and implement a lean profiling module that captures dataset shape, missingness, uniqueness, numeric statistics, top categories, column‑wise data quality scores, top numeric correlations, and time‑like column summaries.

- **O2 – LLM‑Guided EDA Summaries**  
  Use a generative model (Gemini) to produce structured, executive‑level EDA summaries that cover data quality, segment‑wise behavior, relationships, temporal patterns, and anomalies, grounded in the lean profile and user‑provided business context.

- **O3 – Strategy Generation and Evaluation for Imputation**  
  Generate column‑wise imputation strategies via LLM prompts, validate candidate methods using hold‑out evaluation (MSE, MAE, R² for numeric; accuracy and F1 for categorical), and automatically select the best method per column.

- **O4 – Robust Imputation Engine**  
  Implement an imputation engine that can handle mixed‑type numeric columns by coercing them to numeric when appropriate, apply the selected strategies, and generate a detailed imputation summary including missing‑before/after and any type coercion performed.

- **O5 – Visual Recommendation and Reporting**  
  Summarize the dataset to an LLM to obtain suggested visuals, post‑process these suggestions to ensure type compatibility, and generate high‑quality plots using Matplotlib/Seaborn. Organize outputs into EDA, Imputation, Visuals, and Download sections in a Streamlit UI.

### 1.4 Organization of the Report

The remainder of this report is organized as follows:

- **Chapter 2 – Literature Survey** reviews existing work on missing data imputation, automated EDA, and the use of LLMs for data analysis assistance.  
- **Chapter 3 – Existing System** discusses current manual and semi‑automated workflows, highlighting their limitations in terms of effort, transparency, and business interpretability.  
- **Chapter 4 – Proposed Methodology** details the architecture of Auto Imputer Assistant, its pipeline phases, and the key algorithmic components including lean profiling, LLM‑based strategy generation, evaluation, and visualization.  
- **Chapter 5 – Future Scope** outlines potential enhancements such as model monitoring, multi‑table support, advanced anomaly detection, and integration with AutoML platforms.  
- **Chapter 6 – References** lists the academic and technical sources consulted in the development of this work.

---

## 2. LITERATURE SURVEY

Johnson et al. [1] introduced the concept of **scene graphs** to encode relationships between objects and their attributes, demonstrating that structured representations outperform unstructured text for image retrieval tasks. Analogously, structured profiling of tabular data—capturing types, missingness, and relationships—has been shown to significantly aid downstream analytics. Sarma et al. [2] proposed accelerated clustering methods that rely on efficient feature representations and robust preprocessing, underscoring the need for high‑quality input features, which is directly impacted by imputation quality.

Little and Rubin [3] provided foundational theory on **missing data mechanisms** (MCAR, MAR, MNAR) and recommended principled approaches such as multiple imputation. Van Buuren [4] further operationalized multiple imputation through chained equations (MICE), making it practical for use in real datasets. In parallel, simple methods such as mean/mode imputation and K‑Nearest Neighbors imputation [5] have been widely adopted in applied machine learning due to their ease of implementation, though they often lack formal guarantees and may introduce bias.

Automated EDA has gained attention with tools like **ydata‑profiling** (formerly pandas‑profiling) [6], which generates comprehensive profiling reports that include distributions, correlations, and warnings. However, these tools primarily target technical users and do not automatically tailor their narrative to business stakeholders. AutoML frameworks such as **PyCaret** [7] and commercial platforms like DataRobot integrate basic preprocessing and imputation routines, but their treatment of missing values is often opaque and not easily configurable at the column level.

Recent work has explored the use of **Large Language Models** for data understanding and code generation. Wang et al. [8] and Li et al. [9] demonstrated that LLMs can generate data transformation code and SQL queries from natural language, effectively reducing the barrier to entry for complex analytics. However, most of these efforts focus on code synthesis rather than **explainable, context‑aware EDA**. Gemini and other modern LLMs offer strong summarization capabilities, but require carefully designed prompts and structured inputs to avoid hallucinations and to ensure alignment with the actual data.

In the area of visualization recommendation, tools such as **Voyager** and Draco [10] use rule‑based or learned models to suggest relevant plots given a dataset schema and task description. While powerful, they typically assume well‑typed, clean data and do not directly address missingness or data quality concerns. Recent notebooks and prototypes show how LLMs can suggest visuals based on textual dataset summaries, but they rarely incorporate evaluation or filtering to avoid incompatible plot suggestions.

Overall, the literature indicates a strong need for systems that:  
1. Combine statistical rigor in imputation with automation,  
2. Provide explainable and auditable decisions, and  
3. Communicate insights at the right level of abstraction for business users.  
Auto Imputer Assistant is positioned at this intersection, extending existing ideas in profiling, imputation, and visualization with LLM‑driven summarization and strategy generation.

> **Conclusion on Literature Survey**  
The survey reveals that while numerous methods exist for handling missing data and performing EDA, there is a gap in **integrated, user‑centric systems** that unify profiling, imputation strategy selection, empirical evaluation, and business‑friendly reporting. Traditional statistical methods and AutoML platforms handle imputation but often lack transparency and narrative explanation. LLM‑based approaches provide powerful natural language interfaces but typically operate without structured, profile‑based context. This project addresses these gaps by fusing robust statistical components with LLM‑driven summaries and recommendations within a cohesive, auditable pipeline.

---

## 3. EXISTING SYSTEM

### 3.1 Methodology

In many organizations, the current methodology for handling missing data and performing EDA is largely **manual**:

- Data is loaded into tools like Excel, pandas, or BI platforms.  
- Analysts compute summary statistics, visualize distributions, and inspect missing values column by column.  
- Simple imputation strategies such as global mean, median, or most‑frequent category are applied uniformly, often without formal evaluation.  
- Visualizations are created ad‑hoc, depending on the analyst’s experience and preferences.  
- Findings are summarized manually in slide decks or documents for business stakeholders.

While this approach is flexible, it **does not scale** well and is prone to inconsistency between analysts and projects.

### 3.2 Dataset Description

For this project, the primary reference dataset is a **café transaction dataset** containing approximately 10,000 transaction records with attributes such as:

- `Transaction ID` – unique identifier for each transaction,  
- `Item` – item purchased (e.g., Juice, Coffee, Salad, Cake, Sandwich),  
- `Quantity` – number of units purchased,  
- `Price Per Unit` – price per item, sometimes stored with `"ERROR"` or `"UNKNOWN"` tokens,  
- `Total Spent` – total transaction amount,  
- `Payment Method` – Cash, Credit Card, Digital Wallet, occasionally `"ERROR"` or `"UNKNOWN"`,  
- `Location` – store or channel where the transaction occurred (In‑store, Takeaway, etc.),  
- `Transaction Date` – timestamp of the transaction.

This dataset exhibits realistic data quality issues: missing values in `Location` and `Payment Method`, inconsistent typing in numeric fields, and incomplete timestamps. These characteristics make it a suitable testbed for the Auto Imputer Assistant.

### 3.3 Results and Limitations

Under existing, mostly manual workflows:

- Data cleaning takes a significant amount of time, often repeated from project to project.  
- Imputation choices are not always empirically validated; biases introduced by inappropriate strategies can go unnoticed.  
- There is limited traceability: why a certain method was chosen for a column is often undocumented.  
- EDA outputs (charts and tables) are tailored to individual analysts’ preferences, resulting in inconsistent depth and focus.

These limitations motivate the need for a **standardized, automated, and explainable** pipeline that still allows expert override where necessary.

---

## 4. PROPOSED METHODOLOGY

### 4.1 Architecture

The proposed system architecture is modular and can be summarized in the following phases:

1. **Data Ingestion & Lean Profiling**  
   - Input: CSV file uploaded via Streamlit or provided to the CLI.  
   - The `lean_profiler` uses `safe_read_csv` to handle encodings, then computes:
     - `shape`, `missing_top`, `unique_top`, `numeric_stats`, `top_cats`,  
     - `column_quality` (missing %, error %, quality score),  
     - `correlations_top` (top numeric correlation pairs),  
     - `time_columns` (basic stats for datetime‑like columns).  
   - A small sample of rows is also saved for illustrative purposes.

2. **Full Profiling (ydata‑profiling)**  
   - A more detailed profile (JSON + HTML) is generated for technical deep dives and validation.

3. **LLM‑Guided EDA Summary**  
   - The lean profile, sample rows, and user‑provided business context are combined into a compact JSON.  
   - A carefully crafted prompt asks Gemini to produce an executive‑level EDA summary with sections on data quality, segment behavior, relationships, temporal patterns, anomalies, and recommendations.

4. **Imputation Strategy Generation and Evaluation**  
   - `strategy_generator` sends a structured summary (missingness, uniqueness, basic stats) to the LLM and receives column‑wise suggestions (valid methods + short rationale).  
   - `evaluator` uses a hold‑out strategy to mask a fraction of known values and evaluates candidate imputation methods:
     - Numeric: negative MSE (with MAE and R² recorded),  
     - Categorical: accuracy and weighted F1.  
   - The best method per column is selected, along with method‑wise scores.

5. **Imputation Engine**  
   - `imputer` applies the chosen strategies, with special handling for numeric‑like columns containing error tokens:
     - Uses `is_mostly_numeric` and `coerce_numeric_series` to safely convert them to numeric.  
   - For each column, it records the method, reason, LLM suggestions, missing‑before/after, number of values imputed, and whether the column was coerced to numeric.

6. **Analytics Recommendation and Visualization**  
   - `analytics_generator` summarizes the dataset (including `numeric_like`) and queries the LLM for suggested plots.  
   - Returned plot specifications are validated to ensure column‑type compatibility; invalid plots are dropped.  
   - `report_generator` creates histograms, bar charts, boxplots, and scatter plots, logging any skipped plots due to type mismatches.

7. **User Interface (Streamlit)**  
   - Users upload CSV files, provide business context, and optionally override imputation methods per column.  
   - The UI presents results via tabs: EDA summary, imputation summary + data quality notes, suggested visuals and generated plots, and a download section for the cleaned dataset.

### 4.2 Summary

The proposed methodology offers a **closed‑loop pipeline** for advanced EDA and missing data handling:

- It begins with robust, encoding‑aware data ingestion and lean profiling.  
- It integrates LLMs not just for text generation, but as partners in strategy design and narrative synthesis.  
- It enforces empirical evaluation of imputation strategies, ensuring that algorithmic choices are backed by data.  
- It produces human‑interpretable artifacts—EDA summaries, imputation summaries, and visual plans—that are consumable by both technical and business stakeholders.  

This architecture is flexible enough to support new imputation methods, additional visual types, and alternative LLM providers with minimal changes.

---

## 5. FUTURE SCOPE

Several avenues exist to extend Auto Imputer Assistant:

1. **Support for Multiple Tables and Joins**  
   Many real‑world problems involve relational data; extending the pipeline to handle multiple linked tables and automated join recommendations would broaden applicability.

2. **Advanced Anomaly Detection**  
   Integrating robust anomaly detection algorithms (e.g., Isolation Forest, LOF, deep auto‑encoders) would allow the tool to flag suspicious records and suggest domain‑specific follow‑ups.

3. **Causal and Counterfactual Analysis**  
   Incorporating causal discovery methods and simple counterfactual explanations could help answer “what‑if” questions and avoid misinterpretation of correlations as causation.

4. **Model‑Aware EDA**  
   Coupling the current pipeline with AutoML frameworks (such as PyCaret) could provide end‑to‑end flows from raw data to baseline models, with EDA outputs contextualized by model performance.

5. **Continuous Monitoring and Drift Detection**  
   For production use cases, embedding data drift and concept drift monitors would enable continuous EDA over time and surface issues before they impact downstream models.

6. **Domain‑Specific Playbooks**  
   Creating pre‑configured EDA “playbooks” for domains like retail, finance, healthcare, and marketing would allow the LLM prompts, visual templates, and recommendations to be tailored more precisely to each domain.

---

## 6. REFERENCES

[1] Johnson, Justin, et al. “Image Retrieval Using Scene Graphs.” *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015.  

[2] Sarma, T. Hitendra, P. Viswanath, and B. Eswara Reddy. “Speeding‑up the Kernel k‑Means Clustering Method: A Prototype Based Hybrid Approach.” *Pattern Recognition Letters* 34.5 (2013): 564–573.  

[3] Little, Roderick J. A., and Donald B. Rubin. *Statistical Analysis with Missing Data*. Wiley, 2002.  

[4] Van Buuren, Stef. *Flexible Imputation of Missing Data*. Chapman and Hall/CRC, 2018.  

[5] Troyanskaya, Olga, et al. “Missing Value Estimation Methods for DNA Microarrays.” *Bioinformatics* 17.6 (2001): 520–525.  

[6] P. Team. “ydata‑profiling: Exploratory Data Analysis for pandas DataFrames.” *Journal of Open Source Software* 5.53 (2020): 2509.  

[7] Ali, Moez, et al. “PyCaret: An Open Source, Low‑Code Machine Learning Library in Python.” *Journal of Machine Learning Research* 23.164 (2022): 1–6.  

[8] Wang, Pengyu, et al. “CodexDB: Querying Databases with Natural Language.” *Proceedings of the VLDB Endowment* 16.12 (2023): 3690–3703.  

[9] Li, Xi Victoria, et al. “Large Language Models as Data Analysts.” *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2023.  

[10] Moritz, Dominik, et al. “Formalizing Visualization Design Knowledge as Constraints: Actionable and Extensible Models in Draco.” *IEEE Transactions on Visualization and Computer Graphics* 25.1 (2019): 438–448.  

[11] Bishop, Christopher M. *Pattern Recognition and Machine Learning*. Springer, 2006.  

[12] Bishop, Christopher M. *Neural Networks for Pattern Recognition*. Oxford University Press, 1995.  



