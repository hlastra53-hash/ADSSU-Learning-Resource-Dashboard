# ADSSU Student Learning Resource Analytics Dashboard

## Important data notice
The included `ADSSU_Learning_Resource_SIMULATED_Sample_Dataset.csv` contains **simulated example records only**. It is provided for dashboard development and testing. It is NOT actual survey data from Agusan del Sur State University students and must not be presented as research findings.

Replace the sample CSV with actual, authorized, consented survey responses before conducting final research analysis.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the dashboard:

   ```bash
   streamlit run app.py
   ```

## Deploy with GitHub and Streamlit Community Cloud
1. Create a new GitHub repository.
2. Upload the contents of this folder (not the ZIP file itself).
3. In Streamlit Community Cloud, create an app and connect the repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Dataset structure
The CSV includes respondent code, college, program, year level, 8 learning resource categories x 4 rating dimensions (Usage, Preference, Importance, Accessibility), and three descriptive survey fields.

The app supports CSV upload from the sidebar. The uploaded CSV must contain the expected column names.

## Methodology notes
- K-Means is run on selected numeric rating features only.
- Respondent code and student demographic/grouping attributes are excluded from clustering.
- Elbow and Silhouette diagnostics are shown for candidate cluster counts.
- The dashboard's selected K is a practical display starting point; review the cluster diagnostics, sizes, and interpretability before reporting a final solution.
- Accessibility gap = Importance rating - Accessibility rating. A positive gap indicates a perceived concern, not proof of an inventory shortage.
