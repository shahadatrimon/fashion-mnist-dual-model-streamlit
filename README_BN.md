# একদম নতুন Project — TensorFlow ছাড়া

তোমার Screenshot-এর Error হচ্ছে পুরোনো `app.py`-তে `import tensorflow as tf` থাকার কারণে।

এই নতুন Project-এর `app.py`-তে TensorFlow import নেই এবং `requirements.txt`-এ TensorFlow নেই। CNN prediction NumPy দিয়ে হবে।

## ১. ZIP Extract করো

নতুন Folder-এর নাম হবে:

`DualModel_FashionMNIST_FINAL_NO_TENSORFLOW`

পুরোনো `DualModel_FashionMNIST_Streamlit_Ready` Folder আর ব্যবহার করবে না।

## ২. models Folder-এ এই দুইটি ফাইল রাখো

```text
models/
├── cnn_numpy_weights.npz
└── random_forest.joblib
```

তোমার `cnn_numpy_weights.npz` আছে। Google Drive-এর `models` Folder থেকে `random_forest.joblib`-ও Download করে এখানে রাখবে।

## ৩. VS Code-এ নতুন Folder খোলো

File → Open Folder → `DualModel_FashionMNIST_FINAL_NO_TENSORFLOW`

## ৪. Terminal-এ চালাও

```powershell
.\run_app.bat
```

Browser-এ এই নতুন address খুলবে:

`http://localhost:8502`

**8501 নয়।** 8501-এ পুরোনো TensorFlow App চালু থাকতে পারে।

## Manual run

```powershell
python -m pip install --user -r requirements.txt
python -m streamlit run app.py --server.port 8502
```

## মনে রাখবে

এই App-এর `app.py`-তে TensorFlow import নেই। কিন্তু দুইটি model একসঙ্গে prediction দিতে `cnn_numpy_weights.npz` এবং `random_forest.joblib` দুটিই লাগবে।
