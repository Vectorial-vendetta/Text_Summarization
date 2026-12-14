# اجرای آزمایش‌های Text Summarization روی HPC

این راهنما ثبت job، اجرای BART MLE و MarginContrast، و آماده‌کردن خروجی‌های آموزش برای مقایسهٔ مدل‌ها را پوشش می‌دهد.

## انتقال به Legion و آماده‌سازی یک‌باره

اگر شاخه هنوز روی GitHub نیست، فایل `text-summarization-hpc.bundle` را از کنار پوشهٔ محلی پروژه به Legion منتقل کن. از VPN دانشگاه و نام کاربری HPC خودت استفاده کن.

```bash
# روی مک، در پوشه‌ای که text-summarization-hpc.bundle قرار دارد
scp text-summarization-hpc.bundle USERNAME@hpc-legionlogin.polito.it:~/
ssh USERNAME@hpc-legionlogin.polito.it
```

```bash
# روی Legion. برای جلوگیری از تداخل با کپی قبلی، پوشهٔ جدا بساز.
git clone -b codex/hpc-reproduction ~/text-summarization-hpc.bundle ~/text-summarization-hpc
cd ~/text-summarization-hpc
python3.11 --version
hpc/setup.sh gpu
hpc/run.sh prepare
hpc/run.sh cache facebook/bart-base
```

اگر Python 3.11 با نام دیگری فعال است، مسیرش را با `PYTHON_BIN` به `hpc/setup.sh` بده. آماده‌سازی یک‌بارهٔ مدل، داده و ROUGE اینترنت می‌خواهد. پس از آماده‌سازی می‌توانی `HF_HUB_OFFLINE=1` و `HF_DATASETS_OFFLINE=1` را برای jobهای GPU صادر کنی. `prepare` همان سه split نوت‌بوک را می‌سازد و ترتیب شناسه‌های تست را با فایل داخل ریپو چک می‌کند. اگر نسخهٔ آمادهٔ تیم را داری، به‌جای `prepare` مسیر پوشهٔ `train.json`، `validation.json` و `test.json` را با `SAMSUM_DIR` تنظیم کن.

پارتیشن را طبق دسترسی کلاس انتخاب کن. نام پارتیشن و محدودیت زمان را با `sinfo -o '%P %G %l'` ببین. `edu_a40` پارتیشن آموزشی Legion است و `gpu_a40` پارتیشن عمومی آن است. در صورت نیاز `SLURM_ACCOUNT` و `SLURM_QOS` را طبق اطلاعات حساب کلاس تنظیم کن. [راهنمای ورود](https://hpc.polito.it/docs/hpcpolito_guide.pdf#page=17) · [پارتیشن‌های آموزشی](https://hpc.polito.it/docs/hpcpolito_guide.pdf#page=13)

## اولین job و تحویل اولیه

```bash
export PARTITION=edu_a40  # اگر حساب کلاس پارتیشن دیگری دارد، مقدار را عوض کن
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
job=$(hpc/run.sh submit baseline-smoke baseline-smoke-gpu-01)
job=${job%%;*}
printf 'Slurm job ID: %s\n' "$job"
squeue -j "$job"
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed
```

`PD` یعنی در صف و `R` یعنی در حال اجرا. لاگ Slurm در `runs/baseline-smoke-gpu-01-<JOB_ID>.log` ساخته می‌شود. در صورت موفقیت، خود job بعد از ۱۰ گام پیش‌بینی‌ها و مشخصات را در `results/baseline-smoke-gpu-01/step-10/` می‌گذارد. برای نفر ۱ این پوشه و Job ID را بفرست. اگر job خطا داد، Job ID و بخش مربوط به خطا در لاگ را بفرست.

بعد از اولین job می‌توانی همین مسیر را با دادهٔ نمونهٔ MarginContrast هم بررسی کنی.

```bash
hpc/run.sh submit margin-smoke margin-smoke-gpu-01
```

## آموزش کامل

کش BART-large را پیش از ارسال این jobها آماده کن. چون jobهای قبل آفلاین‌اند، برای کش‌کردن مدل اینترنت را فقط برای این فرمان فعال کن.

```bash
env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE -u TRANSFORMERS_OFFLINE hpc/run.sh cache facebook/bart-large
hpc/run.sh submit baseline bart-large-mle-01
hpc/run.sh submit margin bart-large-margin-original-01 /path/to/contrast_train.jsonl /path/to/contrast_dev.jsonl
```

ران‌های کامل ۱۵٬۰۰۰ گام دارند و هر ۵۰۰ گام از validation و test پیش‌بینی می‌گیرند. برای انتخاب step فقط از validation استفاده کنید. در پیش‌فرض MarginContrast، `THETA=15` و `ALPHA=1.0` است. این یک پیکربندی اولیه از مقادیر مقاله است. برای sweep هر مقدار را با شناسهٔ ران مستقل ثبت کن. دو فایل contrastive باید جدای train و dev باشند و برای هر گفت‌وگو `dialogue`، `reference_summary` و لیست `summaries` با جفت‌های `pos` و `neg` داشته باشند. نمونهٔ ۲۰۰تایی ریپو برای تست فنی موجود است. بازتولید کامل نیازمند دادهٔ اصلی در مقیاس مقاله است. [جزئیات مقاله](https://aclanthology.org/2025.coling-main.302.pdf#page=14)

برای اجراهای Extension همین فرمان `submit margin` را با فایل‌های تحویلی هر آزمایش و شناسه‌ای یکتا اجرا کن. seed، BART-large، تنظیمات آموزش و test را برای مقایسه‌های یکسان ثابت نگه دار. اگر `TIMEOUT` شد و checkpoint داری، همان دستور را با همان شناسه و ورودی‌ها و `RESUME=1` دوباره ارسال کن. `WALLTIME` را می‌توانی در حد مجاز پارتیشن عوض کنی. دو checkpoint آخر می‌مانند و فایل پیش‌بینی هر step در پوشهٔ ران باقی می‌ماند.

## تحویل خروجی روی GitHub

برای ران کامل، شماره‌ای را که از validation انتخاب شده به `collect` بده. مثال زیر برای حالتی است که step انتخاب‌شده ۱۵٬۰۰۰ است.

```bash
hpc/run.sh collect bart-large-mle-01 15000
```

پوشهٔ `results/<RUN_ID>/step-<STEP>/` شامل پیش‌بینی‌های validation و test، خروجی‌های متناظر با ID، metrics ثبت‌شدهٔ Trainer و فایل `run_info.json` با SHA داده‌ها، commit، مدل، GPU و Job ID است. `command.txt` و checkpointها در `runs/<RUN_ID>/` می‌مانند. نفر ۵ می‌تواند فایل‌های پیش‌بینی را برای ارزیابی نهایی مصرف کند.

برای انتقال نتیجهٔ اولین job و انتشار روی شاخهٔ کار از مک این فرمان‌ها را اجرا کن.

```bash
cd "$HOME/Documents/New project/Text_Summarization"
mkdir -p results
scp -r USERNAME@hpc-legionlogin.polito.it:~/text-summarization-hpc/results/baseline-smoke-gpu-01 results/
git add results/baseline-smoke-gpu-01
git commit -m "Record baseline GPU smoke test"
git push -u origin codex/hpc-reproduction
```

برای ران‌های بعدی نام پوشه را به شناسهٔ همان ران تغییر بده. اگر کار را در GitHub مرور می‌کنید، PR را از `codex/hpc-reproduction` به `main` باز کنید.
