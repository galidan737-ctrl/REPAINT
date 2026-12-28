# גרסה 2: תקציב סטטי לפי המסכה (ניסויים 5 ו-6)

בוחרים את מספר הדגימות החוזרות r של כל תמונה לפני הדגימה, רק לפי צורת המסכה.
קו הבסיס ההוגן הוא r=3 קבוע, שעולה 730 הפעלות רשת לתמונה. כל כלל עולה בממוצע אותו דבר.

## תוצאות

שני סוגי המסכות יחד, מדדים בתוך החור בלבד.

| תמונות | שיטה | LPIPS (נמוך טוב) | PSNR (גבוה טוב) | הפעלות רשת |
|---|---|---|---|---|
| 30 עד 59 (ניסוי 5) | r=1 | 0.1735 | 17.94 | 250 |
| | **r=3** | **0.1328** | **19.75** | **730** |
| | כלל אורך הגבול | 0.1459 | 19.49 | 730 |
| | r=5 | 0.1276 | 20.12 | 1210 |
| 60 עד 99 (ניסוי 6) | r=2 | 0.1566 | 19.03 | 490 |
| | **r=3** | **0.1387** | **19.44** | **730** |
| | הכלל המשופר | 0.1387 | 19.52 | 730 |
| | r=4 | 0.1280 | 20.25 | 970 |

- **ניסוי 5:** גבול ארוך מ-944.5 פיקסלים מקבל r=5, אחרת r=1. הכלל גרוע מ-r=3 באופן מובהק.
- **ניסוי 6:** מסכות עבות מקבלות r=3. הדקות מסודרות לפי שטח: השליש הקטן r=2, הגדול r=4, והשאר r=3. יצא תיקו עם r=3.

## קבצים

| קובץ | תפקיד |
|---|---|
| `guided_diffusion/mask_budget.py` | מאפייני המסכה, בחירת r וחישוב העלות |
| `test.py` | בחירת r לכל תמונה, מונה הפעלות הרשת, seed קבוע והמשך אחרי עצירה |
| `check_masks.py` | מראה מה כלל אורך הגבול יחליט, לפני שמריצים |
| `compare_static.py` | טבלת ההשוואה של ניסוי 5 |
| `simulate_rules.py` | סימולציית 48 הכללים, והכללים של ניסוי 4 על תמונות 30 עד 59 |
| `final_test.py` | הכלל המשופר וההשוואה של ניסוי 6 |
| `confs/h_*.yml`, `confs/t_*.yml` | ההגדרות של ניסוי 5 ושל ניסוי 6 |
| `jobs/short.sh` | הרצת סקריפט קצר על הקלאסטר |
| `results_h_*.csv`, `results_t_*.csv` | איכות לכל תמונה |
| `log/*/budget.csv` | r, הפעלות הרשת והזמן של כל תמונה |

קוד הדגימה עצמו (`gaussian_diffusion.py`, `scheduler.py`) לא השתנה.
ב-`.gitignore` הוספנו חריג, כדי שקובצי `budget.csv` ייכנסו ל-GitHub. שאר `log/` עדיין לא נכנס.

## לקבל שוב את הטבלאות, בלי להריץ את המודל

    python compare_static.py r3 r1 static r5
    python simulate_rules.py
    python final_test.py

## להריץ הכול מחדש על הקלאסטר

קודם מבצעים את ההתקנה, הורדת המודל והנתונים לפי ה-README. כל הפקודות רצות מתיקיית המאגר.
אם חסרות ספריות בתוך הקונטיינר:

    bash jobs/short.sh -m pip install --user blobfile lpips scikit-image

תמונה שכבר יש לה שורה ב-`log/*/budget.csv` וגם תמונת פלט לא תרוץ שוב. לכן אם נגמר הזמן באמצע, מגישים שוב את אותה פקודה.

**ניסוי 5.** הסף כבר שמור בהגדרות. הוא נקבע רק לפי המסכות, כך:

    bash jobs/short.sh check_masks.py h_thin_static h_thick_static --match-nfe 730 --write

שתי ההרצות, אחת אחרי השנייה:

    sbatch --time=04:00:00 jobs/run.sh h_thin_r3 h_thin_static h_thick_r3 h_thick_static
    sbatch --time=04:00:00 jobs/run.sh h_thin_r1 h_thick_r1 h_thin_r5 h_thick_r5

המדידה:

    bash jobs/short.sh eval2.py h_thin_r3 h_thin_static h_thin_r1 h_thin_r5
    cp results.csv results_h_thin.csv
    bash jobs/short.sh eval2.py h_thick_r3 h_thick_static h_thick_r1 h_thick_r5
    cp results.csv results_h_thick.csv
    bash jobs/short.sh compare_static.py r3 r1 static r5

**ניסוי 6.** לכלל אין הרצה משלו: ה-seed קבוע לכל תמונה, ולכן לוקחים את התמונות מההרצות הקבועות.

    sbatch --time=04:00:00 jobs/run.sh t_thin_r3 t_thick_r3 t_thin_r2 t_thick_r2
    sbatch --time=04:00:00 jobs/run.sh t_thin_r4 t_thick_r4

המדידה:

    bash jobs/short.sh eval2.py t_thin_r2 t_thin_r3 t_thin_r4
    cp results.csv results_t_thin.csv
    bash jobs/short.sh eval2.py t_thick_r2 t_thick_r3 t_thick_r4
    cp results.csv results_t_thick.csv
    bash jobs/short.sh final_test.py

הפקודה `eval2.py` דורסת את `results.csv` של הניסויים הקודמים. בסוף מחזירים אותו עם `git checkout results.csv`.
