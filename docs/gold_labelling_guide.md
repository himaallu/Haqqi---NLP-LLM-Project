# Gold labelling guide: which law articles answer each question?

Sheet: `data/gold/gold_to_label.xlsx` (91 test questions). Fill in columns F, G, H only.

## The one question to ask

> If a UAE labour lawyer answered this worker, **which articles of Federal Decree-Law
> No. 33 of 2021 would they rely on?**

Label what the question needs, not what any system suggested.

## For each row

1. **Read the question (column D)** fully. Identify the worker's main problem, and any
   second problem they clearly ask about.
2. **Look at the suggestions (column E).** They are hints from several sources, in article
   order. Some are wrong, and the right one may be missing.
3. **Write the article numbers in column F**, separated by semicolons: `51; 53`
   - Usually **1–3 articles**. Rarely more than 4.
   - Add any article that applies, suggested or not (all 74 are in the *articles* tab).
   - If no article of this law applies, write `none`.
4. **Column G, confidence:** `high`, `medium` or `low`.
5. **Column H, notes:** anything unusual, e.g. "also asks about visa", "pre-2022 facts",
   "domestic worker", "unclear what happened".

## Rules that keep labels consistent

**Include**
- The article that **gives the right or sets the rule** the worker is asking about.
- A second article only if the question **clearly raises it** (e.g. gratuity amount
  **and** late payment → 51 and 53).
- The **procedure article** when the worker asks *how to claim*, complain, go to court or
  enforce a judgment (54; 55 for court fees).

**Do not include**
- General articles that apply to everything (1 Definitions, 2 Objectives, 3 Scope)
  unless the question is about them (e.g. "does this law cover free-zone workers?" → 3).
- Penalty articles (58–64) unless the worker asks what fine the employer faces.
- Articles that are merely related. Ask yourself: "would the lawyer cite it?"

**Special cases**
- **Domestic workers** (maids, nannies, household drivers): covered by a different law
  → `none`, and note "domestic worker".
- **Free-zone with its own law** (DIFC, ADGM): `none`, note it.
- **Not employment law at all** (criminal case, visa only, rent): `none`.
- **Events before 2022:** still label under the **current** law (Decree-Law 33/2021),
  and write "pre-2022" in notes.
- **Unclear question:** label your best reading, set confidence `low`, explain in notes.
- **Employer asking** (not a worker): label the same way.

## Quick reference: common problems and their articles

Use as a starting point, not a rule. Always check the question.

| Problem | Usual articles |
|---|---|
| Salary unpaid / late / partly paid | 22 (+ 25 if deductions, + 53 if final dues after leaving) |
| Overtime pay | 19 |
| Deductions from salary | 25 |
| Passport or ID kept by employer | 13 |
| Experience certificate, return ticket | 13 |
| End-of-service gratuity (amount, eligibility) | 51 (52 if part-time or flexible work) |
| Final settlement paid late after leaving | 53 |
| Resignation, contract ending, non-renewal | 42 (+ 43 for notice) |
| Notice period | 43 |
| Dismissed without notice for misconduct | 44 |
| Worker leaving without notice (employer breach, abuse) | 45 |
| Unfair / arbitrary dismissal, compensation | 47 |
| Probation (resigning or dismissed during it) | 9 |
| Recruitment or visa costs charged to the worker | 6 (9 if about repaying during probation) |
| Non-compete clause | 10 |
| Employment contract, offer letter | 8 |
| Working hours, Ramadan hours | 17 |
| Weekly rest day | 21 |
| Public holidays | 28 |
| Annual leave, leave salary | 29 |
| Maternity leave | 30 |
| Sick leave | 31 |
| Work injury | 37 (38 if compensation refused) |
| Warning letters, disciplinary penalties | 39 (40 suspension) |
| Absconding / unlawful absence report | 50 |
| Company sold, new owner | 48 |
| Waiver of rights, signed "received all dues" | 65 |
| How to complain to MoHRE, labour court, enforcing a judgment | 54 |
| Court fees | 55 |
| Harassment, forced labour | 14 |

## Worked examples

1. *"My company hasn't paid my salary for 3 months and is keeping my passport."*
   → `22; 13`, high.
2. *"I resigned after 4 years. They say I get no gratuity because I resigned."*
   → `51`, high. (Add `42` only if they also ask whether the resignation was valid.)
3. *"I won my labour case but the company won't pay. How do I enforce the judgment?"*
   → `54`, high.
4. *"I am a housemaid and my sponsor has not paid me."* → `none`, note "domestic worker".
5. *"Can my employer cancel my visa while I am on sick leave?"* → `31`, medium,
   note "also visa question".

## Working with the lawyer (agreement check)

- Give the lawyer a **fresh copy** of the sheet (re-export it, or delete your answers):
  they must not see your labels.
- Ask them to label the **first 30–50 questions** using this same guide.
- Import theirs separately:
  `python src/paper/gold_sheet.py import data/gold/gold_lawyer.xlsx --annotator lawyer`
- We measure agreement, then go through disagreements together; the lawyer's view
  decides, and the final set becomes the gold.

## Time and tips

- About 2–3 minutes per question; the 91 take roughly 3–4 hours. Do them in 2–3 sittings.
- Keep the *articles* tab open in a second window.
- When unsure between two articles, include both and mark `medium`, rather than guessing one.
- Save as `.xlsx` (not CSV) so the Arabic and formatting are kept, then send the file back.
