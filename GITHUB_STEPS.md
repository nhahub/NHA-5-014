# رفع المشروع على GitHub (6 أفراد)

قبل أي حاجة: شغّلوا `python run_all.py` على جهاز واحد، علشان النوتبوكس تترفع وفيها النتايج.
ابعتوا لكل واحدة النوتبوكس بتاعتها من الجهاز ده.

## 1. صاحبة الريبو (مرة واحدة)
1. على github.com: New repository، اسمه `retail-intelligence`، من غير README.
2. Settings ثم Collaborators ثم ضيفي الخمسة.
3. من تيرمنال VS Code جوه فولدر المشروع:

```bash
git init
git branch -M main
git add .gitignore README.md GITHUB_STEPS.md requirements.txt run_all.py app.py .streamlit .vscode notebooks/common.py data/README.txt outputs/README.txt reference
git commit -m "Project setup and dashboard"
git remote add origin https://github.com/USERNAME/retail-intelligence.git
git push -u origin main
```

## 2. كل واحدة (بعد ما تقبل الدعوة)
```bash
git config --global user.name "Your Name"
git config --global user.email "your-github-email@example.com"
git clone https://github.com/USERNAME/retail-intelligence.git
cd retail-intelligence
```
انسخي النوتبوكس بتاعتك جوه فولدر `notebooks`، وبعدين:

```bash
git pull
git add notebooks/اسم_الملف.ipynb
git commit -m "Add notebook: اسم الجزء"
git push
```

| الشخص | الملفات |
|---|---|
| 1 | 01_data_understanding, 02_cleaning |
| 2 | 03_eda |
| 3 | 04_features |
| 4 | 05_segmentation, 06_baseline |
| 5 | 07_two_stage_model |
| 6 | 08_evaluation, 09_tuning |

لو `git push` اترفض: اعملي `git pull --rebase` وبعدين `git push`.
ملف الداتا مش بيترفع (حجمه كبير)، وده مقصود.
