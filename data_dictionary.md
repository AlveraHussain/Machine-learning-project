# Data dictionary

The source CSV is included in `data/loan_approval_dataset.csv`. Column names and
text values are trimmed on load. The source does not specify monetary units or
loan-term units, so the application uses the values as supplied.

| Column | Type | Meaning | Model use |
| --- | --- | --- | --- |
| loan_id | Integer | Application identifier | Excluded |
| no_of_dependents | Numeric | Number of dependents | Input |
| education | Category | Graduate or Not Graduate | Input |
| self_employed | Category | Yes or No | Input |
| income_annum | Numeric | Annual income | Input |
| loan_amount | Numeric | Requested loan amount | Input |
| loan_term | Numeric | Loan duration in dataset units | Input |
| cibil_score | Numeric | Credit score | Input |
| residential_assets_value | Numeric | Value of residential assets | Input |
| commercial_assets_value | Numeric | Value of commercial assets | Input |
| luxury_assets_value | Numeric | Value of luxury assets | Input |
| bank_asset_value | Numeric | Value of bank assets | Input |
| loan_status | Category | Approved or Rejected | Target |

The target is encoded as 1 for Approved and 0 for Rejected. Numeric inputs use
median imputation and standardization. Categories use most-frequent imputation
and one-hot encoding. Preprocessing is fitted on the training split only.
