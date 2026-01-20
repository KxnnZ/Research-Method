from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re

MODEL_DIR = r"C:\Users\kenzr\Documents\Research_Method\best_roberta_phishing_model-20251214T124452Z-1-001\best_roberta_phishing_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

app = FastAPI()

DOMAIN_WHITELIST = {
    "google.com","accounts.google.com","mail.google.com","support.google.com",
    "microsoft.com","outlook.com","office.com","live.com","azure.com",
    "apple.com","icloud.com","itunes.com",
    "amazon.com","amazon.co.uk","amazon.de","amazon.co.jp",
    "aws.amazon.com",
    "paypal.com",
    "stripe.com",
    "github.com","gitlab.com","bitbucket.org",
    "linkedin.com",
    "facebook.com","instagram.com","meta.com",
    "twitter.com","x.com",
    "whatsapp.com","telegram.org",
    "discord.com",
    "reddit.com",
    "dropbox.com",
    "zoom.us",
    "slack.com",
    "netflix.com",
    "spotify.com",
    "openai.com",
    "cloudflare.com",
    "digitalocean.com",
    "heroku.com",
    "oracle.com",
    "ibm.com",
    "intel.com",
    "amd.com",
    "nvidia.com",
    "booking.com",
    "airbnb.com",
    "uber.com",
    "grab.com",
    "tokopedia.com",
    "shopee.co.id",
    "bukalapak.com",
    "blibli.com",
    "alibaba.com",
    "aliexpress.com",
    "ebay.com",
    "bca.co.id",
    "mandiri.co.id",
    "bni.co.id",
    "bri.co.id",
    "danamon.co.id",
    "hsbc.com",
    "citibank.com",
    "standardchartered.com"
}

SENDER_WHITELIST = {
    "no-reply@google.com",
    "security-noreply@google.com",
    "no-reply@microsoft.com",
    "account-security-noreply@account.microsoft.com",
    "noreply@github.com",
    "security@github.com",
    "security-noreply@linkedin.com",
    "no-reply@linkedin.com",
    "no-reply@paypal.com",
    "service@paypal.com",
    "no-reply@amazon.com",
    "account-update@amazon.com",
    "no-reply@tokopedia.com",
    "no-reply@shopee.co.id"
}

WHITELIST_REDUCTION = 0.1

def extract_email(s: str) -> str:
    m = re.search(r'([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})', s, re.I)
    return m.group(1).lower() if m else ""

def get_domain(email: str) -> str:
    return email.split("@", 1)[1].lower() if "@" in email else ""

class EmailIn(BaseModel):
    subject: str = ""
    from_email: str = ""
    body: str = ""

@app.post("/scan-email")
def scan_email(data: EmailIn):
    from_email_norm = extract_email(data.from_email)
    from_domain = get_domain(from_email_norm)

    text = f"From: {from_email_norm}\nSubject: {data.subject}\n\n{data.body}"

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    with torch.no_grad():
        out = model(**inputs)
        logit = out.logits.squeeze()
        prob = torch.sigmoid(logit).item()

    reduction = 0.0
    reasons = []

    if from_email_norm in SENDER_WHITELIST:
        reduction = WHITELIST_REDUCTION
        reasons.append(from_email_norm)
    elif from_domain in DOMAIN_WHITELIST:
        reduction = WHITELIST_REDUCTION
        reasons.append(from_domain)

    final_score = max(0.0, min(1.0, prob - reduction))

    if final_score < 0.7:
        label = "safe"
    elif final_score <= 0.8:
        label = "suspicious"
    else:
        label = "phishing"

    return {
        "from_email": from_email_norm,
        "from_domain": from_domain,
        "risk_score_model": round(prob, 4),
        "risk_score_final": round(final_score, 4),
        "whitelist_reduction": reduction,
        "label": label,
        "reasons": reasons
    }
