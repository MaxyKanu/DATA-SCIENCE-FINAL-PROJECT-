"""Interactive research dashboard for Sierra Leone's 2024 Global Findex survey.

Launch from the project root with python -m streamlit run app/app.py.
All descriptive estimates reuse the calculations in analysis.py.
"""

from pathlib import Path
import json
import math
import pickle
import sys
import warnings

# Resolve imports and files from this script, independent of the terminal folder.
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

import altair as alt
import pandas as pd
import streamlit as st

from analysis import (
    ACCESS, BARRIERS, BINARY, CASH, DEMOGRAPHICS, DIGITAL, DURATION, EMERGENCY,
    RISKS, SAVINGS, SAVING_COLORS, demographic_summary, distribution, filter_data,
    savings_by_capability, savings_overlap, summary, validate_data,
)
from report_export import build_project_report
from saving_prediction import load_model, probability_of_mobile_saving


TITLE = "Digital Financial Capability and Savings Choices in Sierra Leone"
PAGES = [
    "Overview", "Savings choices", "Digital capability", "Financial resilience",
    "Historical trends", "Prediction", "Methods and findings",
]
CLEAN_PATH = ROOT / "data/processed/findex_sl_clean.csv"
MODEL_PATH = ROOT / "outputs/models/mobile_saving_capability_logistic.joblib"

st.set_page_config(page_title=TITLE, page_icon="💳", layout="wide", initial_sidebar_state="auto")
st.markdown(f"<style>{(APP_DIR / 'styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def read_clean(path, modified_ns):
    """The file timestamp invalidates the cache after notebook 04 is rerun."""
    return validate_data(pd.read_csv(path))


@st.cache_resource(show_spinner=False)
def read_model(path, modified_ns):
    """Keep the trusted fitted pipeline in memory and surface version differences."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model = load_model(path)
    version_warning = any(w.category.__name__ == "InconsistentVersionWarning" for w in captured)
    return model, version_warning


def percent(value):
    """Show missing estimates explicitly when a question has no available answers."""
    return f"{value:.1f}%" if pd.notna(value) else "Unavailable"


def download_table(frame, name):
    """Expose aggregate results only. Respondent rows never enter download tables."""
    st.download_button(
        "Download this table", frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{name}.csv", mime="text/csv", key=f"download_{name}", on_click="ignore",
    )


def table_details(frame, name):
    with st.expander("View values and response counts"):
        st.dataframe(frame, hide_index=True, width="stretch")
        download_table(frame, name)


def bar_chart(frame, name, value="weighted_yes_percent", method_colors=False, legend=None):
    """Use a fixed percentage scale and tooltips with available respondent counts."""
    plotted = frame.loc[frame[value].notna()].copy()
    if plotted.empty:
        st.info("No substantive answers are available for this question in the selected group.")
        table_details(frame, name)
        return
    tooltips = [
        alt.Tooltip("label:N", title="Measure"),
        alt.Tooltip(f"{value}:Q", title="Weighted percent", format=".1f"),
        alt.Tooltip("answered_n:Q", title="Available answers", format=","),
    ]
    if "yes_n" in plotted:
        tooltips.append(alt.Tooltip("yes_n:Q", title="Yes answers", format=","))
    color = alt.value("#176B87")
    if method_colors:
        color = alt.Color("label:N", scale=alt.Scale(domain=list(SAVINGS.values()), range=SAVING_COLORS), legend=None)
    if legend:
        color = alt.Color(f"{legend}:N", scale=alt.Scale(domain=["No", "Yes"], range=["#667D91", "#176B87"]),
                          legend=alt.Legend(title="Capability answer"))
    encoding = {
        "x": alt.X(f"{value}:Q", scale=alt.Scale(domain=[0, 100]), title="Weighted percentage",
                   axis=alt.Axis(values=[0, 20, 40, 60, 80, 100], labelExpr="datum.value + '%'")),
        "y": alt.Y("label:N", sort=plotted.label.drop_duplicates().tolist(), title=None,
                   axis=alt.Axis(labelLimit=285)),
        "color": color, "tooltip": tooltips,
    }
    if legend:
        encoding["yOffset"] = alt.YOffset(f"{legend}:N", sort=["No", "Yes"])
    chart = alt.Chart(plotted).mark_bar(cornerRadiusEnd=4, size=20).encode(**encoding)
    height = max(180, len(plotted.label.unique()) * (85 if legend else 57))
    chart = chart.properties(height=height).configure_view(strokeWidth=0).configure_axis(
        gridColor="#E5ECF2", labelColor="#344E65", titleColor="#536B7E", labelFontSize=13,
    )
    st.altair_chart(chart, width="stretch")
    if (frame.answered_n.between(1, 29)).any():
        st.caption("At least one estimate has fewer than 30 available answers. Treat that estimate cautiously.")
    table_details(frame, name)


def section(title, description):
    st.subheader(title)
    st.write(description)


def reset_filters():
    """Run before the widgets are recreated so one click restores every default."""
    defaults: dict[str, tuple[object, ...]] = {"filter_age": (15, 99)}
    for _, (column, labels) in DEMOGRAPHICS.items():
        defaults[f"filter_{column}"] = tuple(labels)
    st.session_state.update(defaults)
    st.session_state["cohort_filters"] = defaults


def sidebar(data):
    """Keep page navigation in its native sidebar; open filters above the charts."""
    if "cohort_filters" not in st.session_state:
        reset_filters()
    with st.sidebar:
        st.markdown('<div class="brand"><span aria-hidden="true">▥</span> Findex Sierra Leone</div>', unsafe_allow_html=True)
        page = st.radio("Explore the project", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        st.caption("Reference year 2024 · Release 2025")

    fixed = page in ["Historical trends", "Prediction", "Methods and findings"]
    if fixed:
        return page, data, True, st.container()

    # A popover overlays the page and therefore never narrows the chart area.
    # Its contents remain mounted when closed, retaining each filter selection.
    with st.popover("Respondent filters", icon=":material/tune:"):
        st.markdown("### Respondent filters")
        st.caption("Choose groups, then click outside this panel to close it. Charts update automatically.")
        # Restore values after returning from a page where filters are not shown.
        for key, value in st.session_state["cohort_filters"].items():
            if key not in st.session_state:
                st.session_state[key] = value
        ages = st.slider("Age range", min_value=15, max_value=99, key="filter_age")
        selections = {}
        for title, (column, labels) in DEMOGRAPHICS.items():
            selections[column] = st.multiselect(
                title,
                options=list(labels),
                format_func=lambda value: str(labels.get(value, value)),
                key=f"filter_{column}",
            )
        st.button("Reset filters", on_click=reset_filters, width="stretch")
        st.session_state["cohort_filters"] = {
            "filter_age": ages,
            **{f"filter_{column}": chosen for column, chosen in selections.items()},
        }
    return page, filter_data(data, ages, selections), False, st.container()


def overview(data):
    st.subheader("Reported savings methods")
    saving = summary(data, SAVINGS)
    cards = st.columns(3)
    for box, row in zip(cards, saving.itertuples(index=False)):
        box.metric(str(row.label), percent(row.weighted_yes_percent))
        box.caption(f"{int(row.answered_n):,} available answers · weighted Yes rate")
    st.caption("Each savings question has its own response group. A person may report several methods.")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### Savings choices")
            bar_chart(saving, "overview_savings", method_colors=True)
    with right:
        with st.container(border=True):
            st.markdown("### Digital capability")
            skills = summary(data, {k: DIGITAL[k] for k in ["ever_read_text", "phone_has_lock"]})
            for row in skills.itertuples():
                st.metric(row.label, percent(row.weighted_yes_percent))
                st.caption(f"{row.answered_n:,} available answers")
            st.write("The digital capability page also examines texting, phone PIN skills, reported risks and savings associations.")
    st.markdown("### Questions this project investigates")
    st.write(
        "Which savings methods do respondents use? How do digital capabilities vary across groups? "
        "Which barriers do people report, and how are saving choices associated with financial resilience?"
    )
    st.info("Digital capability is measured through specific survey questions. The project does not calculate a validated overall literacy score.")


def savings_page(data):
    section("Savings choices", "Compare saving through financial institutions, mobile money, and groups or outside-family people.")
    bar_chart(summary(data, SAVINGS), "savings_choices", method_colors=True)
    st.caption("Group or outside-family person is the wording covered by the survey. Saving cash at home is not measured directly here.")
    method = st.selectbox("Savings method to compare", list(SAVINGS), format_func=lambda key: SAVINGS[key], key="saving_method")
    group = st.selectbox("Compare by", list(DEMOGRAPHICS), key="saving_group")
    st.markdown(f"### {SAVINGS[method]} by {group.lower()}")
    bar_chart(demographic_summary(data, method, group), "savings_demographics")
    with st.expander("Explore overlapping savings methods"):
        st.write("These four categories use only respondents who answered both the mobile-money and group/person saving questions.")
        bar_chart(savings_overlap(data), "savings_overlap", value="weighted_percent")
    st.divider()
    # These survey items specifically measure mobile-money account barriers.
    # Keep their eligible response groups intact when switching saving methods.
    if method == "mobile_money_saving":
        section("Barriers to mobile-money accounts",
                "Respondents could report several barriers. Available-answer groups differ across the questions.")
        barriers = summary(data, BARRIERS)
        bar_chart(barriers, "mobile_money_barriers")
        available = barriers.dropna(subset=["weighted_yes_percent"])
        if not available.empty:
            top = available.loc[available.weighted_yes_percent.idxmax()]
            st.write(f"The most frequently reported barrier in this selection is {top['label'].lower()} "
                     f"at {percent(top.weighted_yes_percent)}, among {int(top.answered_n):,} available answers.")
    else:
        st.info(
            f"Barrier questions for {SAVINGS[method].lower()} saving are unavailable in this dashboard dataset. "
            "Select Mobile money to explore reported barriers to mobile-money accounts."
        )
    st.divider()
    section("Reasons for paying merchants in cash",
            "Payment context across savings methods. This question describes the subgroup with a recorded substantive cash-payment reason.")
    bar_chart(distribution(data, "cash_payment_reason", CASH), "cash_payment_reasons", value="weighted_percent")


def digital_page(data):
    section("Digital capability and safety",
            "Examine specific experiences, practical phone skills and reported financial risks.")
    st.info("Changing a phone PIN/password refers to the device lock. Stranger requests for a mobile-money PIN are a separate survey question.")
    bar_chart(summary(data, DIGITAL), "digital_experience")
    st.caption("Text sending was asked after text reading. Phone PIN skill was asked among people whose phone had a lock. Each denominator follows that question.")
    topic = st.selectbox("Explore another dimension", ["Access difficulties", "Financial risks and recovery"], key="digital_topic")
    if topic == "Access difficulties":
        bar_chart(summary(data, ACCESS), "digital_access")
    else:
        bar_chart(summary(data, RISKS), "digital_risks")
        st.caption("Sending money after an unknown request is conditional on receiving a request. Recovery is conditional on a reported wrong-number transfer.")
    st.divider()
    indicator = st.selectbox("Capability indicator", list(DIGITAL), format_func=DIGITAL.get, key="digital_indicator")
    group = st.selectbox("Compare capability by", list(DEMOGRAPHICS), key="digital_group")
    st.markdown(f"### {DIGITAL[indicator]} by {group.lower()}")
    bar_chart(demographic_summary(data, indicator, group), "digital_demographics")
    st.markdown("### Savings within capability groups")
    bar_chart(savings_by_capability(data, indicator), "savings_capability", legend="capability_answer")
    st.caption("Both the capability and saving answer must be recorded. These comparisons show associations within selected response groups.")


def resilience_page(data):
    section("Financial resilience", "Explore reported difficulty raising emergency money and how long households could cover expenses after losing their main income.")
    question = st.selectbox("Resilience question", ["Raising emergency money", "Covering expenses after income loss"], key="resilience_question")
    column, labels = (
        ("emergency_difficulty", EMERGENCY) if question == "Raising emergency money" else ("expense_duration", DURATION)
    )
    bar_chart(distribution(data, column, labels), "resilience_overall", value="weighted_percent")
    method = st.selectbox("Compare by savings method", list(SAVINGS), format_func=SAVINGS.get, key="resilience_method")
    st.markdown(f"### {question} by reported {SAVINGS[method].lower()} saving")
    left, right = st.columns(2, gap="large")
    for container, code, title in [(left, 0, "Reported no saving through this method"), (right, 1, "Reported saving through this method")]:
        with container:
            st.markdown(f"#### {title}")
            bar_chart(distribution(data.loc[data[method].eq(code)], column, labels), f"resilience_{code}", value="weighted_percent")
    st.caption("Each group contains people with both a substantive savings answer and a substantive resilience answer. The survey does not establish that saving caused resilience.")
    st.write("These measures describe households' capacity to handle financial pressure. Household living costs and price inflation require separate price and expenditure data.")


def history_page():
    section("Historical financial inclusion", "Published national estimates for adults aged 15 or older across the available Global Findex survey years.")
    try:
        history_path = ROOT / "outputs/tables/historical_inclusion.csv"
        if history_path.is_file():
            trends = pd.read_csv(history_path)
        else:
            # Reuse notebook 08's source values and conversion if its export is missing.
            waves = pd.read_csv(ROOT / "data/raw data/findex_sl_country_waves.csv")
            if not (waves.codewb.eq("SLE") & waves["group"].eq("all") & waves.group2.eq("all")).all():
                raise ValueError("Expected national Sierra Leone estimates.")
            indicators = {
                "account_t_d": "any_account_pct",
                "fiaccount_t_d": "financial_institution_account_pct",
                "mobileaccount_t_d": "mobile_money_account_pct",
            }
            shares = waves.set_index("year")[list(indicators)].sort_index()
            if not (shares.ge(0) & shares.le(1) | shares.isna()).all().all():
                raise ValueError("Expected published shares between zero and one.")
            trends = shares.mul(100).rename(columns=indicators).reset_index()
        columns = ["any_account_pct", "financial_institution_account_pct", "mobile_money_account_pct"]
        if trends["year"].tolist() != [2011, 2014, 2017, 2021, 2024]:
            raise ValueError("Unexpected survey years.")
        # Only the 2011 mobile-money estimate may be missing.
        required = trends[columns].isna()
        required.loc[trends["year"].eq(2011), "mobile_money_account_pct"] = False
        if required.any().any():
            raise ValueError("A published survey estimate is missing.")
        if not trends[columns].stack().dropna().between(0, 100).all():
            raise ValueError("Expected percentages between 0 and 100.")
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Run notebook 08 to restore the historical inclusion table. {error}")
        return
    st.caption("National historical view · Demographic filters do not apply")
    index = trends.set_index("year")
    names = {
        "any_account_pct": "Any account", "financial_institution_account_pct": "Financial institution",
        "mobile_money_account_pct": "Mobile money",
    }
    selected = st.selectbox("Account measure for summary cards", columns, index=2, format_func=names.get)
    start, end = index.loc[2014, selected], index.loc[2024, selected]
    a, b, c = st.columns(3)
    a.metric(f"{names[selected]} · 2014", percent(start))
    b.metric(f"{names[selected]} · 2024", percent(end))
    c.metric("Change · 2014–2024", f"{end - start:+.2f} pp")
    long = trends.melt(id_vars="year", value_vars=columns, var_name="series", value_name="percent").dropna()
    long["measure"] = long.series.map(names)
    # Only measured years enter the chart. Connecting segments show the observed trend.
    chart = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=3).encode(
        x=alt.X("year:Q", title="Survey year", scale=alt.Scale(domain=[2011, 2024]),
                axis=alt.Axis(values=[2011, 2014, 2017, 2021, 2024], format="d")),
        y=alt.Y("percent:Q", title="Adults aged 15 or older (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("measure:N", title=None, scale=alt.Scale(
            domain=list(names.values()), range=["#102A43", "#24587A", "#176B87"]),
            legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("year:Q", title="Survey year", format="d"),
                 alt.Tooltip("measure:N", title="Measure"), alt.Tooltip("percent:Q", title="Percent", format=".2f")],
    ).properties(height=340).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")
    st.caption("Markers are published observations. Connecting lines do not provide estimates between surveys. Mobile-money ownership in 2011 is unavailable.")
    table_details(trends, "historical_inclusion")
    st.write("Account ownership describes access. The saving questions describe reported use for saving and have different response groups.")
    st.info("Any account and financial institution each have five observations. Mobile money has four. Future-year forecasting would require a reconciled historical series and successful chronological backtesting.")
    st.markdown("[Source · World Bank Global Findex downloads](https://www.worldbank.org/en/publication/globalfindex/download-data)")


def additional_prediction(target):
    # Each target has its own training sample and held-out evaluation.
    path = ROOT / "outputs/models/additional_savings.json"
    if not path.exists():
        st.error("Install outputs/models/additional_savings.json from the dashboard update.")
        return
    fit = json.loads(path.read_text())[target]
    label = SAVINGS[target]
    st.subheader(f"{label} saving")
    st.caption(f"2024 survey · {fit['training']} training respondents · {fit['tested']} held out")
    with st.form(f"profile_{target}"):
        age = st.number_input("Age", 15, 99, 30, key=f"{target}_age")
        inputs = {}
        for field, (column, labels) in DEMOGRAPHICS.items():
            inputs[column] = st.selectbox(field, list(labels), index=None, format_func=labels.get,
                                          key=f"{target}_{column}")
        submit = st.form_submit_button("Calculate probability")
    if submit:
        if None in inputs.values():
            st.warning("Complete every profile field.")
        else:
            weights = fit["coef"]
            score = fit["intercept"] + weights["age"] * (age - fit["mean"]) / fit["sd"]
            for column, value in inputs.items():
                score += weights[f"{column}_{value}"]
            st.metric(f"Estimated probability of reported {label.lower()} saving",
                      f"{100 / (1 + math.exp(-score)):.1f}%")
            lo, hi = fit["ages"]
            if not lo <= age <= hi:
                st.warning(f"Age {age} is outside the training ages of {lo} to {hi}. Interpret this estimate cautiously.")
    st.subheader("Model evaluation")
    st.write(f"On the held-out sample, {fit['positives']} reported this method. "
             f"Accuracy was {fit['accuracy']:.1%}, compared with {fit['baseline']:.1%} for always "
             f"predicting the most common training answer. ROC AUC was {fit['auc']:.3f}.")
    st.caption("Exploratory demographic model. Evaluation counts each held-out respondent equally.")


def prediction_page():
    target = st.selectbox("Savings method to predict", list(SAVINGS), index=1, format_func=SAVINGS.get)
    if target != "mobile_money_saving":
        additional_prediction(target)
        return
    section("Profile estimate", "Use the fitted logistic regression model to estimate the probability of reported mobile-money saving for a comparable 2024 profile.")
    st.caption("Fixed model population · 423 respondents · 338 training · 85 held out for evaluation")
    st.write("The model uses age, sex, education, income quintile, residence, text-reading experience and phone-lock practice.")
    try:
        model_modified_ns = MODEL_PATH.stat().st_mtime_ns
        model, version_warning = read_model(str(MODEL_PATH), model_modified_ns)
    except (OSError, ValueError, ImportError, EOFError, AttributeError, pickle.UnpicklingError) as error:
        st.error(f"The saved capability model could not be loaded. Run notebook 06 in your project environment. {error}")
        return
    if version_warning:
        st.warning("The model was saved using a different scikit-learn version. Use the environment from notebook 06, or rerun notebook 06 in this environment before relying on predictions.")
    with st.form("profile_form"):
        st.markdown("### Enter a comparable survey profile")
        left, right = st.columns(2)
        with left:
            owner = st.selectbox("Does the person own a phone?", ["Select an answer", "Yes", "No", "Unknown"], key="profile_owner")
            age = st.number_input("Age", min_value=15, max_value=85, value=30, step=1, key="profile_age")
            sex = st.selectbox("Sex", ["Select an answer", "Female", "Male"], key="profile_sex")
            education = st.selectbox("Highest education", ["Select an answer", "Primary or less", "Secondary", "Tertiary or more"], key="profile_education")
        with right:
            income = st.selectbox("Household income quintile", ["Select an answer", "Poorest quintile", "Second quintile", "Middle quintile", "Fourth quintile", "Richest quintile"], key="profile_income")
            residence = st.selectbox("Residence", ["Select an answer", "Rural", "Urban"], key="profile_residence")
            read = st.selectbox("Has ever read a text message", ["Select an answer", "Yes", "No", "Unknown"], key="profile_read")
            lock = st.selectbox("Phone has a lock", ["Select an answer", "Yes", "No", "Unknown"], key="profile_lock")
        submitted = st.form_submit_button("Calculate probability", type="primary", width="stretch")
    if submitted:
        # Remove an earlier result before validating this submitted profile.
        st.session_state.pop("profile_result", None)
        responses = [sex, education, income, residence, read, lock]
        if owner != "Yes":
            st.warning("This model requires a phone-owning profile with recorded text-reading and phone-lock answers.")
        elif any(value in ["Select an answer", "Unknown"] for value in responses):
            st.warning("Complete every profile field with a substantive answer before calculating.")
        else:
            profile = {
                "age": int(age), "female": {"Female": 1, "Male": 2}[sex],
                "educ": {"Primary or less": 1, "Secondary": 2, "Tertiary or more": 3}[education],
                "inc_q": {"Poorest quintile": 1, "Second quintile": 2, "Middle quintile": 3, "Fourth quintile": 4, "Richest quintile": 5}[income],
                "urbanicity": {"Rural": 1, "Urban": 2}[residence],
                "ever_read_text": int(read == "Yes"), "phone_has_lock": int(lock == "Yes"),
            }
            probability = probability_of_mobile_saving(model, profile)
            st.session_state["profile_result"] = {
                "probability": probability, "age": age, "model_modified_ns": model_modified_ns,
                "description": f"Submitted profile · age {age}, {sex.lower()}, {education.lower()}, {income.lower()}, "
                               f"{residence.lower()}, read a text message {read.lower()}, phone lock {lock.lower()}.",
            }
    # The submitted snapshot remains visible when the evaluation weighting changes.
    result = st.session_state.get("profile_result")
    if result and result["model_modified_ns"] == model_modified_ns:
        st.metric("Estimated probability of reported mobile-money saving", f"{100 * result['probability']:.1f}%")
        st.progress(result["probability"])
        st.write(result["description"])
        st.caption("This is an estimate learned from the selected 2024 survey group. It has no future-year reference.")
        if result["age"] > 80:
            st.warning("The model learned from ages 15 to 80. This estimate extends that pattern to an older age and should be interpreted cautiously.")
    st.divider()
    show_model_evaluation()


def show_model_evaluation():
    section("Model evaluation", "All three models below were tested on the same 85 held-out respondents. The original five-input model used a different sample.")
    try:
        comparison = pd.read_csv(ROOT / "outputs/tables/model_capability_comparison.csv")
        confusions = pd.read_csv(ROOT / "outputs/tables/model_capability_confusions.csv")
        weighting = st.radio("Evaluation weighting", ["Unweighted", "Survey weighted"], horizontal=True, key="model_weighting")
        chosen = comparison.loc[comparison.evaluation.eq(weighting)].copy()
        if len(chosen) != 3 or not chosen.test_n.eq(85).all():
            raise ValueError("The exported comparison does not match the documented holdout.")
        augmented = chosen.loc[chosen.model.eq("Demographics plus digital indicators")].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{100 * augmented.accuracy:.1f}%")
        b.metric("ROC AUC", f"{augmented.roc_auc:.3f}")
        c.metric("Brier score", f"{augmented.brier:.3f}")
        st.caption("Higher accuracy and ROC AUC indicate better discrimination here. Lower Brier score indicates smaller squared probability errors.")
        st.dataframe(chosen.drop(columns="evaluation"), hide_index=True, width="stretch")
        download_table(chosen, "model_comparison")
        counts = confusions.set_index("model").loc["Demographics plus digital indicators"]
        matrix = pd.DataFrame(
            [[int(counts.true_no), int(counts.false_yes)], [int(counts.false_no), int(counts.true_yes)]],
            index=["Actual No", "Actual Yes"], columns=["Predicted No", "Predicted Yes"],
        )
        st.markdown("#### Confusion matrix")
        st.dataframe(matrix, width="stretch")
        st.caption("Unweighted respondent counts · Classification threshold 0.5 · The matrix is fixed when evaluation weighting changes.")
    except (OSError, KeyError, ValueError, IndexError) as error:
        st.error(f"Run notebook 06 to restore the model evaluation exports. {error}")
    with st.expander("How to interpret the prediction"):
        st.write(
            "The augmented model learned from 338 respondents and was evaluated once on 85 others. "
            "It achieved 61.2% unweighted accuracy and 68.9% survey-weighted accuracy in that holdout. "
            "These results are exploratory and have no external validation or probability calibration assessment. "
            "A profile probability estimates reported saving within the selected response population. "
            "Changes to profile inputs do not establish effects of an intervention."
        )


def methods_page(data):
    section("Methods and findings", "A guide to the research questions, data, findings and interpretation of this dashboard.")
    st.markdown("""
### Project overview

This project examines how adults in Sierra Leone reported saving, what obstacles respondents reported to owning a mobile-money account, and how savings choices relate to digital capability and financial resilience. Account ownership matters for access. Reported saving captures one way people use financial services or informal arrangements.

### How to use the dashboard

| Page | What to explore |
|---|---|
| Overview | Compare the three reported saving methods and see selected phone capability indicators. |
| Savings choices | Compare methods by demographic group, explore overlap, and select Mobile money to see reported account barriers. |
| Digital capability | Explore texting, phone security, access difficulties and reported financial risks. |
| Financial resilience | Compare difficulty raising emergency money and how long people could cover expenses after losing income. |
| Historical trends | Compare national account ownership across five survey years. Select an account measure to update the summary cards and expand the table for published values. |
| Prediction | Choose a saving method, enter a profile, and review the estimate alongside the model evaluation. |
| Methods and findings | Read full-sample results, response coverage, methodology, limitations and sources. |

Use the dark left sidebar to change pages. On the first four pages, **Respondent filters** above the charts opens the filter panel. Click outside the panel to close it; your selections remain active. **Reset filters** restores the full sample. Historical trends uses national estimates, Prediction uses the submitted profile, and this guide reports full-sample findings. Download the formatted PDF report or the numeric findings as CSV from the section below.

### Data sources and preparation

The main analysis uses the Sierra Leone Global Findex survey of adults aged 15 or older, conducted in 2024 and released in 2025. The cleaning notebook keeps the survey weights and records substantive, blank, unknown and refused answers separately. Survey routing determines who was asked certain questions. The historical view uses separate published national account-ownership estimates for 2011, 2014, 2017, 2021 and 2024. Mobile-money ownership is available from 2014 in this series.
""")
    st.caption(f"Full 2024 survey sample · {len(data):,} respondents")
    st.markdown("### Findings from the full 2024 sample")
    indicators = {
        **SAVINGS,
        "ever_read_text": DIGITAL["ever_read_text"],
        "barrier_lack_money": "Lack of money as a mobile-money account barrier",
    }
    findings = summary(data, indicators)
    coverage = pd.DataFrame([
        {"indicator": column, "label": label, **data[column + "_status"].value_counts().to_dict()}
        for column, label in {**SAVINGS, **DIGITAL, **ACCESS, **RISKS, **BARRIERS}.items()
    ]).fillna(0)
    findings_export = findings[[
        "indicator", "label", "weighted_yes_percent", "answered_n", "yes_n", "unavailable_n",
    ]].copy()
    st.markdown("### Download the report or data")
    st.caption("The PDF is a formatted, multi-section project report. The CSV contains the full-sample finding values and counts.")
    report_col, csv_col = st.columns(2)
    with report_col:
        st.download_button(
            "Download professional PDF report",
            data=build_project_report(data, findings, coverage, ROOT / "outputs"),
            file_name="digital_finance_sierra_leone_report.pdf",
            mime="application/pdf", key="download_project_report_pdf", on_click="ignore",
            width="stretch",
        )
    with csv_col:
        st.download_button(
            "Download findings as CSV",
            data=findings_export.to_csv(index=False).encode("utf-8-sig"),
            file_name="digital_finance_sierra_leone_findings.csv",
            mime="text/csv", key="download_project_findings_csv", on_click="ignore",
            width="stretch",
        )
    st.table(pd.DataFrame({
        "Measure": findings["label"],
        "Weighted Yes": findings["weighted_yes_percent"].map(percent),
        "Available answers": findings["answered_n"],
    }))
    st.write(
        "Each percentage describes the people with a substantive answer to that question. "
        "The same person may report multiple methods. Compare the response counts when interpreting differences."
    )
    st.markdown("### Calculation rules")
    st.write(
        "Each Yes percentage equals 100 times the sum of survey weights for Yes answers divided by "
        "the sum of weights for all substantive Yes and No answers to that question. "
        "On filtered pages, filters are applied first. Counts show actual surveyed people, while percentages use their survey weights."
    )
    st.code("weighted Yes percentage = 100 × sum(weights for Yes) / sum(weights for Yes or No)", language=None)
    st.write(
        "Unknown, refused and blank answers are excluded from that question's denominator. "
        "A blank may reflect survey routing. Counts below 30 are flagged as a readability aid, "
        "and this threshold does not establish statistical reliability. The dashboard provides no design-based confidence intervals."
    )
    st.markdown("### Response coverage in the full sample")
    st.dataframe(coverage, hide_index=True, width="stretch")
    download_table(coverage, "full_sample_coverage")
    st.markdown("""
### Prediction methods and evaluation

The Prediction page uses three separate logistic regression models to estimate whether a profile would report each saving method in the 2024 survey. Each model is fitted on its training respondents and checked on a separate set of respondents held out during fitting.

| Saving method | Inputs | Training / held out | Holdout accuracy | ROC AUC |
|---|---|---:|---:|---:|
| Mobile money | Demographics, ever read a text message and phone lock | 338 / 85 | 61.2% | 0.666 |
| Financial institution | Demographics | 798 / 200 | 92.0% | 0.762 |
| Group or outside-family person | Demographics | 799 / 200 | 60.0% | 0.517 |

These are unweighted evaluation results from the supplied models. Demographics include age, sex, education, income quintile and residence. The mobile-money form requires a phone-owning profile with substantive answers to the two phone questions. An age above 80 extends beyond that model's training age range, so the page flags the estimate.

Accuracy counts correct classifications. ROC AUC measures how well the model ranks people who reported saving above those who did not. A value near 0.5 indicates ranking close to chance. Only 16 of the 200 holdout respondents reported financial institution saving. Always predicting the most common answer achieved 92.0% accuracy for that method and 60.0% for group saving, matching the models' respective accuracies. Each method was evaluated on its own response group, so compare scores in the context of the sample and baseline.

### Limitations

- **Question coverage.** Respondents reported their own experiences. Phone skills and safety practices capture parts of digital capability. A comprehensive digital financial literacy score and direct evidence about saving cash at home are outside the dashboard's measurements.
- **Different response groups.** Survey routing, blanks, and unknown or refused answers change the available counts. A blank can mean a question was skipped. Mobile-money account barriers use responses to account-access questions. Equivalent barrier fields for the other saving methods are unavailable in the cleaned data.
- **Uncertainty in subgroup estimates.** Small groups can yield unstable percentages. The output flags small counts and omits design-based confidence intervals.
- **Associations and timing.** The respondent data are a snapshot of 2024. The charts can describe links between reported saving, capability and resilience. Establishing cause and effect would require a different research design.
- **Historical coverage.** The trend chart measures national account ownership at published survey years. The series has gaps between surveys and the dashboard provides no future-year forecast.
- **Prediction scope.** Model estimates apply to comparable survey profiles. The evaluation uses one holdout per method, with no independent external validation or calibration assessment.
""")
    st.markdown("### Implications to investigate")
    st.write(
        "The recorded skills gaps support investigating practical phone and digital safety education. "
        "The prevalence of lack-of-money answers also supports investigating affordability and household resources. "
        "Evaluating whether these approaches change saving behaviour requires additional evidence."
    )
    with st.expander("Dashboard verification checklist"):
        st.markdown("""
| View | Expected behaviour |
|---|---|
| Descriptive pages | Changing a demographic filter updates the selected respondent count. Reset filters restores the full sample. |
| Savings choices | Selecting Mobile money shows its account barriers. The other choices explain the available data. |
| Historical trends | Changing the account measure updates the summary cards. The mobile-money value for 2011 stays blank. |
| Prediction | An incomplete submission shows a validation message. A complete profile returns an estimate labelled with the selected method. |
| Methods and findings | Findings and response coverage use the full sample, even after applying a filter on another page. |
""")
    st.markdown("### Sources")
    st.markdown("[World Bank · Sierra Leone Global Findex microdata and questionnaire](https://microdata.worldbank.org/catalog/7973)")
    st.markdown("[World Bank · Historical country data](https://www.worldbank.org/en/publication/globalfindex/download-data)")
    st.markdown("[UNCDF · National Digital and Financial Literacy Baseline Survey, Sierra Leone](https://www.uncdf.org/article/8994/national-digital-financial-literacy-baseline-survey-sierra-leone)")
    st.caption("UNCDF provides external context. Its respondents and literacy scores are not merged with the Findex respondent records.")


def main():
    """Load one cleaned file and route to the selected page."""
    st.markdown(
        '<div class="mast"><span><i aria-hidden="true"></i>Sierra Leone</span><span>Global Findex · 2024 survey</span></div>'
        f'<header class="hero">'
        f'<h1>{TITLE}</h1><p>Explore savings choices, digital capabilities and financial resilience.</p></header>',
        unsafe_allow_html=True,
    )
    try:
        data = read_clean(str(CLEAN_PATH), CLEAN_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"The cleaned dataset could not be loaded. Run updated notebook 04 first. {error}")
        st.stop()
    page, filtered, fixed, content_panel = sidebar(data)
    pages = {
        "Overview": lambda: overview(filtered),
        "Savings choices": lambda: savings_page(filtered),
        "Digital capability": lambda: digital_page(filtered),
        "Financial resilience": lambda: resilience_page(filtered),
        "Historical trends": history_page,
        "Prediction": prediction_page,
        "Methods and findings": lambda: methods_page(data),
    }
    with content_panel:
        if not fixed:
            st.caption(f"{len(filtered):,} of {len(data):,} respondents selected · Percentages use survey weights · n means available respondents")
            if filtered.empty:
                st.info("No respondents match these filters. Adjust a selection or use Reset filters.")
                return
            if len(filtered) < 30:
                st.warning("Fewer than 30 respondents match these filters. Subgroup estimates may be unstable.")
        pages[page]()
        st.markdown('<div class="footer">Global Findex · Sierra Leone · Survey year 2024 · Respondents aged 15 or older</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
