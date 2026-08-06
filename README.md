# ⌨️ Keystroke Biometric Authenticator

## 📌 What is this?
This is a Machine Learning anomaly detection system. It doesn't just check *what* password you type; it checks *how* you type it. We are measuring **Dwell Time** (how long a key is pressed) and **Flight Time** (the gap between key presses) to catch imposters using geometric distance math.

---

## 🤝 How to Contribute (For Teammates)

If you are helping collect data or write code, use this exact 4-step loop every single time. **Do not skip Step 1.**

### Step 1: ALWAYS Sync First
Before you start working or recording data, pull the latest changes from GitHub to your computer:
> `git pull origin main`

### Step 2: Do Your Work
Run the Python script, collect your keystroke data, or write new code. 

### Step 3: Save Your Work Locally
Once you have new data, package it up and commit it:
> `git add .`
> `git commit -m "Type your name and what you did here"`
*(Example: `git commit -m "Added 50 typing samples for Rahul"`)*

### Step 4: Push to the Cloud
Send your saved work back to the master repository for the rest of the team:
> `git push origin main`

## 📂 Folder Structure

To keep this project organized and academic, please put your files in the correct directories. Do not dump files in the root folder!

* 📁 `data/` - All raw keystroke logs and `.csv` datasets go here.
* 📁 `src/` - All Python source code (like `collector.py` and the math engine) goes here.
* 📁 `notebooks/` - Jupyter Notebooks (`.ipynb`) used for data cleaning and Scikit-Learn training.
* 📁 `docs/` - Research papers, PDFs, literature reviews, and our final project report.
* 📁 `visualizations/` - Saved graphs (Accuracy curves, Confusion Matrices) for the PPT.

---

## 🚀 Collaboration Rules

For this project, **all approved collaborators have direct push access to the `main` branch.** 

You do not need to create separate branches or submit Pull Requests. Just use the standard `git pull`, `git commit`, and `git push` loop to upload your data directly to `main`. If you hit a merge conflict, check the Troubleshooting section below.
---
⚠️ **Important Rule:** Never commit junk files, virtual environments, or `.pyc` files. Keep the repository clean!
