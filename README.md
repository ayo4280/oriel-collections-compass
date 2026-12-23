# Oriel Credit: Collections Compass

**Why repayment fell at a UK short-term lender, which late loans will default, and who to contact, how and when.**
Data Scientist track of a cross-functional collections project (Amdari consulting engagement).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![BigQuery](https://img.shields.io/badge/BigQuery-sandbox-4285F4) ![scikit-learn](https://img.shields.io/badge/scikit--learn-logistic%20regression-orange) ![statsmodels](https://img.shields.io/badge/statsmodels-IV%20%26%20tests-informational)

**Live dashboard:** [ayo4280.github.io/oriel-collections-compass/web-dashboard](https://ayo4280.github.io/oriel-collections-compass/web-dashboard/)

![Dashboard overview](docs/screenshots/01-overview.png)

---

## Contents
1. [Business problem](#1-business-problem)
2. [Results at a glance](#2-results-at-a-glance)
3. [Data](#3-data)
4. [Tools](#4-tools)
5. [Method](#5-method)
6. [Why repayment fell](#6-why-repayment-fell)
7. [Default prediction model](#7-default-prediction-model)
8. [Fairness and explanations](#8-fairness-and-explanations)
9. [Contact strategy](#9-contact-strategy)
10. [Recovery uplift](#10-recovery-uplift)
11. [Repository structure](#11-repository-structure)
12. [How to run](#12-how-to-run)
13. [Limitations and next steps](#13-limitations-and-next-steps)

---

## 1. Business problem
**Oriel Credit** lends £100–£1,500 for 14–90 days through its app: about 42,000 loans to 18,000 customers a year.
Between Q1 and Q3 2026 the share of loans **repaid in full by the due date fell from 91% to 79%**. Each point is
worth about £189,000 a year. Every late customer got the same treatment: an SMS on the due date, then calls worked
**in alphabetical order** by a 24-agent team (14 in-house, 10 at a partner call centre).

Leadership suspected Oriel was lending to riskier borrowers. The brief asked the team to **find the real cause
before spending money on a fix**, then build a model that flags high-risk accounts early, with a contact strategy
attached.

**My scope (Data Scientist):** the cleaning the model depends on, the prediction target and features, the default
model, the evaluation and fairness report, and the contact-strategy recommendation with a projected uplift.

## 2. Results at a glance

| Question | Answer |
|---|---|
| Did borrowers get riskier? | **No.** Credit scores at application were flat (564–567), and on-time repayment fell in every credit-score band. Re-weighting Q3 to Q1's borrower mix changes the rate by −0.3 points. |
| What caused the 12-point fall? | **Card auto-debits failing (9.2 points)** after a switch to a new processor, PROC_B, in May 2026 (77% on time vs 92% on the old one). **Manual payers (2.9 points)**: from June, half of all reminders went through an SMS route where three quarters never arrive. |
| Does early contact work? | **Yes.** The alphabetical call order is a natural experiment: surnames A–G are called around day 3 and roll 30% of the time; P–Z around day 10, 49%. Each day of delay adds about **3 points** of default risk. |
| How good is the model? | **Test AUC 0.66** (alphabetical order today: 0.40). Its top 25% holds **35%** of future defaults (alphabetical: 19%). Stable (PSI 0.02). |
| Is it fair? | Calibrated across ages and regions, and not a hidden age score. Employment status and income band added no accuracy, so **they were removed**. |
| What is the strategy worth? | **About £0.98m a year** of extra cash recovered (range £0.62m–£1.22m), against a £75k project budget. |

## 3. Data
Nine CSV extracts from Oriel's loan system, payment processor, SMS platform, call logs, app and credit reference
agency, covering October 2025 to November 2026 (extract date 4 November 2026). The raw data is **not included** in
this repository (see [How to run](#12-how-to-run)).

| File | Rows | Contents |
|---|---|---|
| loans | 42,168 | Amount, term, due date, status, closed date |
| payments | 46,506 | Every payment attempt, its result, failure reason and processor |
| customers | 18,360 | Employment, income band, payday, region, channel, SMS opt-in |
| sms_reminders | 88,665 | Every reminder, the SMS route used and whether it was delivered |
| agent_calls | 19,691 | Call outcomes and promises to pay |
| digital_nudges | 2,548 | Email, WhatsApp and push messages, opened and clicked |
| app_events | 78,000 | In-app behaviour |
| credit_reference_pulls | 35,652 | Credit score, debt, missed payments, CCJs |
| collections_agents | 24 | Team and shift times |

**Data problems found and fixed** ([cleaning log](reports/01_cleaning_log.csv)):
- **Mixed date formats:** 2,371 dates written DD/MM/YYYY. Read naively, 1 October becomes 10 January.
- **Duplicates:** 168 duplicate loans and 277 duplicate payments.
- **Bad payment records:** 120 payments for test or unknown loans.
- **Inconsistent text:** £ signs in amounts, mixed-case statuses, 48 agent IDs for 24 agents, two naming styles for app events.
- **Time zones:** payment times were in UTC while every other file used UK time.
- **Not merged:** 1,064 customers share a name and birth year with another record but disagree on region and sign-up date. They were flagged rather than merged, because merging different borrowers would corrupt repayment histories.

## 4. Tools
Python (pandas, NumPy), **BigQuery sandbox** (loaded from Colab; Airbyte documented as the production route),
scikit-learn, statsmodels, SciPy, Matplotlib, Plotly (web dashboard), Google Colab.

## 5. Method

| Notebook | Step |
|---|---|
| [01_load_clean_bigquery](notebooks/01_load_clean_bigquery.ipynb) | Audit and clean the 9 files, agree definitions, measure the baseline, load the warehouse into BigQuery |
| [06_features_target](notebooks/06_features_target.ipynb) | Prediction point, target, leakage rules, 53 features, time-based split |
| [07_model](notebooks/07_model.ipynb) | Baselines, three candidate models, model choice, single test, stability |
| [08_fairness_explain](notebooks/08_fairness_explain.ipynb) | Fairness by group, proxy check, mitigation, final model, reason codes |
| [09_contact_strategy](notebooks/09_contact_strategy.ipynb) | Natural experiment, agent time, retries, call timing, channels, strategy, uplift, rollout test |
| [src/collect_results.py](src/collect_results.py) | Root-cause decomposition and the summary used by the dashboard |

(Notebooks 02–05 belong to the other roles in the project: process mapping, warehouse design and the analyst's dashboards.)

**Agreed definitions** ([full list](reports/01_definitions.csv)):
- **On time:** repaid in full by the due date.
- **Rolled (model target):** still unpaid 30 days after the due date. Only 2 of nearly 4,000 late payers paid after day 30, so a roll is effectively a default. This links the Collections view (30 days) and the Risk view (90 days).
- **Prediction point:** the end of the due date. The model only sees what Oriel knew by then.

## 6. Why repayment fell
![On-time repayment by quarter](reports/figures/01_on_time_by_quarter.png)

| Evidence | Finding |
|---|---|
| Borrower credit scores by quarter | Flat: 565, 563, 565, 567 average; 11.4–11.7% under 450 |
| On-time by credit-score quarter | Every band fell, by 11–14 points |
| Auto-debit on-time by processor | PROC_A 91–93% → PROC_B 77–78% |
| Reminder delivery by SMS route | ROUTE_A ~90% delivered; ROUTE_B ~24% (`SENDER_ID_BLOCKED`), carrying half of all reminders since June 2026 |
| Decomposition of the 12-point fall | Auto-debits 9.2 points, manual payers 2.9 points, borrower mix −0.3 points |

![Why repayment fell](docs/screenshots/02-causes.png)

## 7. Default prediction model
- **Population:** 6,059 late loans whose 30-day window had fully closed. The last 30 days before the extract were excluded from training, because there only the cured loans are known yet (a censoring trap).
- **Split by due date:** train Oct 2025 – Jul 2026, validation Aug 2026, test 1 Sep – 5 Oct 2026.
- **Leakage rules:** no calls, nudges, retries or overdue notices after the due date; credit pulls only from before disbursement; earlier loans' outcomes only once they were known.

**Test results** (loans the model never saw):

| Method | AUC (95% CI) | Defaults in top 25% |
|---|---|---|
| **Final model: logistic regression** | **0.657** | **35.4%** |
| Logistic regression with employment & income | 0.660 (0.63–0.69) | 35.9% |
| Gradient boosting | 0.652 | 35.4% |
| Random forest | 0.650 | 35.4% |
| Credit score rule | 0.553 | 30.6% |
| Largest balance first | 0.518 | 27.8% |
| **Alphabetical (today)** | **0.401** | **19.3%** |

Logistic regression was chosen by a rule fixed in advance: keep the simplest model unless another beats it on
validation by more than chance (bootstrap). It also gives explainable, calibrated scores.

| Test ROC, gains and calibration | Drivers |
|---|---|
| ![ROC, gains and calibration](reports/figures/07_test_roc_gains_calibration.png) | ![Coefficients](reports/figures/07_coefficients.png) |

**Risk bands on test loans:** High 59% rolled, Medium 42%, Low 28%. The score is stable (PSI 0.02) and holds an AUC
of 0.58–0.70 in every month; retraining monthly is recommended.

## 8. Fairness and explanations
- **How it was tested:** 5,447 out-of-time scores. Each group (age band, region, employment, income band, phone type) was checked for calibration, ranking accuracy and error rates.
- **Not an age score:** the average score is flat across ages (correlation −0.02). Age and region are never model inputs.
- **Gig/contract workers** who later paid were flagged High 1.34 times as often as average, partly because they really do roll more (44% vs 37%).
- **Change made:** employment status and income band added no accuracy (AUC 0.660 → 0.657), so the final model leaves them out (UK GDPR data minimisation). The fairness effect was mixed, so employment groups stay on the monitoring list.
- **Watch list:** customers aged 55+ (only 84 loans), unemployed customers and students.
- **Reason codes:** every score comes with plain-English, actionable reasons. For example, *"No valid phone number on file · Reminders failed: invalid number · Fell 30+ days behind on an earlier loan"*.

![Calibration by group](reports/figures/08_calibration_by_group.png)

## 9. Contact strategy
![Alphabet natural experiment](reports/figures/07_alphabet_effect.png)

- **The alphabet experiment:** surname groups have the same predicted risk, credit score and age, but are called on different days. An instrumental-variable estimate gives **+3.3 points** of roll risk per day of delay for Medium and Low-risk customers and **+1.8** for High-risk. Early calls help the customers who *can* pay, so the score should decide the *kind* of contact, not only the order.
- **A third of calls can't help:** 12% go to numbers already known to be invalid, and 22% chase *technical* payment failures. Only 10% of those were retried, and **every retry succeeded**.
- **Channels:** nudges went to similar customers. **WhatsApp cut rolls by 6.5 points (p = 0.002)**; email and push had no effect.
- **Timing:** customers answer 46% of calls at 5–8pm vs 27% at 9am, but the in-house team works 09:00–17:30.

| Segment | First action | Channel and timing |
|---|---|---|
| Technical failure | Automatic retry, day 1 and day 3 | In-app push + WhatsApp, no call unless both retries fail |
| No valid phone number | Ask for a new number | Email + in-app push |
| High risk | Supportive affordability call, payment plan | Call + WhatsApp, day 1–2, 17:00–20:00 |
| Medium risk | Early reminder call | WhatsApp day 1, call by day 2 |
| Low risk | Light-touch reminder | WhatsApp day 1, call by day 3 if unpaid |

The strategy also proposes contact limits for Compliance to confirm (FCA CONC 7) and a vulnerability rule.

## 10. Recovery uplift

| Lever | Low | Central | High |
|---|---|---|---|
| A. Retry technical failures | £396k | £529k | £628k |
| B. Earlier first calls (time freed from wasted calls) | £154k | £308k | £370k |
| C. WhatsApp on day 1 | £73k | £146k | £219k |
| **Total per year** | **£623k** | **£982k** | **£1,216k** |

**Not counted:** fixing the processor and the SMS route, which should reduce late payments in the first place.
**How to confirm it:** replace the alphabet with a random 50/50 split. About 12 weeks detects a 5-point drop in roll
rate (5 weeks for an 8-point drop).

![Uplift](reports/figures/09_uplift.png)

## 11. Repository structure
```
oriel-collections-compass/
├── README.md
├── requirements.txt
├── notebooks/        01, 06, 07, 08, 09 (executed, with outputs)
├── src/              collect_results.py (root-cause decomposition and summary)
├── reports/          result tables (CSV), results_summary.json, figures/
├── artifacts/        trained models (.joblib) and their configs (.json)
├── web-dashboard/    index.html: self-contained interactive dashboard
├── docs/screenshots/ dashboard pages
└── data/             raw/ and processed/ (empty: data not published)
```

## 12. How to run
1. **Put the data in place:** copy the nine CSV extracts into `data/raw/`.
2. **Install:** `pip install -r requirements.txt`.
3. **Run the notebooks in order:** 01 → 06 → 07 → 08 → 09, then `python src/collect_results.py`.
4. **Optional, BigQuery:** in Google Colab, set `COLAB_PROJECT` and `GCP_PROJECT_ID` (a free BigQuery sandbox project) in each notebook's first cell. The notebooks then read and write the warehouse dataset `oriel_collections`. Without a project ID they run fully on local files.
5. **Dashboard:** open `web-dashboard/index.html` in any browser. It's self-contained, with no server or internet needed.

## 13. Limitations and next steps
- **Modest model:** an AUC of 0.66 means the score is a prioritisation tool, not a verdict. It should be retrained monthly.
- **Estimated uplift:** the figures come from historical patterns and need confirming with the randomised rollout.
- **Synthetic data:** the data is synthetic project data; figures show the method, not Oriel's real book.
- **Next steps:**
  - automate the daily call list (the data engineer's step);
  - monitor fairness monthly;
  - add the outcomes of the new contact strategy to the training data, so the model learns how customers respond to treatment (uplift modelling).

---
*Ayodele Sodiya · Amdari consulting project · Data Scientist track*
