Loan Approval Prediction

**Loan Approval Studio** is a local academic website that predicts whether a loan application is likely to be labelled Approved or Rejected. It uses a scikit-learn logistic regression model. An optional AI assistant connects to Ollama's `qwen2.5:0.5b` model to explain project concepts and prediction summaries.

**Student** Alvera Hussain  
**Roll number** 07  
**Program** AI  
**Section** A

## Website features

- **Overview** displays dataset size, training and test counts, and accuracy.
- **Loan predictor** accepts 11 application features and displays an estimated approval score and predicted label.
- **Decision threshold** can be adjusted from 0.05 to 0.95. The default is 0.50.
- **AI assistant** sends questions to local Ollama. You can adjust temperature and optionally include the latest prediction summary.
- **Model insights** shows accuracy, precision, recall, F1 score and a confusion matrix. Adjust the evaluation threshold to explore how the results change.

## Requirements

- Windows and VS Code for the steps below
- Python 3.11 or 3.12
- Ollama with `qwen2.5:0.5b` for the AI assistant
- A browser

The predictor and evaluation pages work without Ollama. The assistant requires the local Ollama service and model.

## Setup in VS Code

1. Extract the project ZIP if needed.
2. Open the **Loan_Approval_Website** folder in VS Code. The folder should contain `server.py` and `requirements.txt`.
3. Select **Terminal → New Terminal**.
4. Create a virtual environment and install the dependencies in PowerShell.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

5. Open Ollama and check the installed models in another terminal.

   ```powershell
   ollama list
   ```

   If `qwen2.5:0.5b` is missing, download it.

   ```powershell
   ollama pull qwen2.5:0.5b
   ```

   If Ollama is not running, start the Ollama desktop app or run `ollama serve` in a separate terminal.

6. Start the website from the project folder.

   ```powershell
   .\.venv\Scripts\python.exe server.py
   ```

7. Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser. Keep the terminal open while using the website. Press **Ctrl+C** to stop it.

After setup, you can also double-click `start.bat`. The server trains the classifier from the included CSV at startup, which may take a few seconds.

## How prediction works

1. The server loads `data/loan_approval_dataset.csv` and cleans the data.
2. It splits the records into training and test sets using a stratified 80/20 split with random seed 42.
3. A pipeline scales numeric features, encodes categories and trains logistic regression.
4. The prediction form sends its values to the server. The model calculates an estimated approval score.
5. The score is compared with the selected threshold to produce Approved or Rejected.

The form includes income, loan amount, loan term, CIBIL score, dependents, education, self-employment and four asset values. The loan identifier is excluded from training.

The assistant uses the local Ollama chat API at `http://127.0.0.1:11434`. When enabled, the prediction summary includes the score, label and threshold. Application fields are not automatically sent to the assistant. Questions you type are sent to the local model. No ChatGPT API key is required.

## Model results

The following results use the held-out test set at the default threshold of 0.50. Precision, recall and F1 treat Approved as the positive class.

| Metric | Result |
| --- | ---: |
| Dataset records | 4,269 |
| Training records | 3,415 |
| Test records | 854 |
| Accuracy | 91.45% |
| Precision | 92.10% |
| Recall | 94.35% |
| F1 score | 93.21% |
| Majority baseline accuracy | 62.18% |

### Confusion matrix

| Actual status | Predicted Rejected | Predicted Approved |
| --- | ---: | ---: |
| Rejected | 280 | 43 |
| Approved | 30 | 501 |

The model correctly classified 781 of 854 test records. Results can change when the threshold changes.

## Project files

```text
Loan_Approval_Website/
  server.py                     Python server, model and Ollama connection
  requirements.txt              Python dependencies
  start.bat                     Windows launcher after setup
  README.md                     Setup and project guide
  data/
    loan_approval_dataset.csv    Training and evaluation data
  static/
    index.html                  Website layout
    style.css                   Website appearance
    app.js                      Navigation, forms and API requests
```

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Ollama offline | Start Ollama, then select **Check connection** in the website. |
| Model missing | Run `ollama pull qwen2.5:0.5b`, then check the connection again. |
| Python package missing | Run the install command in step 4 using the virtual environment. |
| Port 8501 already in use | Stop the earlier website server with Ctrl+C and start it again. |
| CSV file missing | Make sure the `data` folder and CSV are beside `server.py` as shown above. |
| Website does not open | Check the terminal for the running server message and open the local address in step 7. |

## Project scope

This is an educational demonstration. The model learns historical approval labels. Its score does not establish repayment ability or guarantee loan approval. Real lending use would require independent validation, fairness assessment and appropriate human oversight.
