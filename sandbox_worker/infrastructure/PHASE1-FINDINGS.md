# Phase 1 — AWS Account Check

Region for this whole project: **ap-south-1 (Mumbai)**. Nothing has been
created in AWS. Status below reflects what has actually been verified,
not what's merely documented as a plan.

## Status Table

| # | Check | Status | Result |
|---|---|---|---|
| 1 | Free Plan status + its own expiration (console **home** widget, not the Credits page) | **OPEN - requires your console** | Credits page confirmed: $100 credit, $0 used, expires 2027-09-16. Free **Plan** status itself (separate, shorter clock - see note below) not yet confirmed from the console-home widget. |
| 2 | `t4g.micro`/`t3.micro` "Free tier eligible" badge in the ap-south-1 launch wizard | **OPEN - requires your console** | Not yet checked against your specific account/region. |
| 3 | EC2 vCPU quota in ap-south-1 | **OPEN - requires your console** | Not yet checked. |
| 4 | Pricing Calculator estimate | **ATTEMPTED, LOW CONFIDENCE - see below** | Could not obtain an authoritative, ap-south-1-specific number via available tools. Do not treat the figure below as verified. |
| 5 | Billing/cost alert configured | **OPEN - requires your console** | Not yet confirmed done. |
| 6 | This file updated | Done (this edit) | |

**I have no AWS Console, CLI, or credential access in this environment.**
Checks 1, 2, 3, and 5 can only be completed by you, looking at your own
logged-in console - this isn't a policy choice, it's a hard capability
limit. Re-run them yourself and paste back what you see.

## 1. Free Plan status (separate from credit expiration)

Your Credits page shows the **credit** expires 2027-09-16 (12 months out
- consistent with the newer account model). The **Free Plan** itself is
a separate, shorter clock: 6 months from account creation or credit
exhaustion, whichever is first - independently confirmed via AWS's own
account-management docs, not shown on the Credits page. For an account
created 2026-09-16, that points to roughly **2027-03-16**, six months
*before* the credit itself expires.

**Where to check the actual number for your account:** AWS Management
Console **home page** (right after login, `console.aws.amazon.com`) -
look for a Free Plan / "days remaining" widget. Not the Billing →
Credits page, which only shows the credit clock.

**Still needed from you:**
- [ ] Days remaining shown on the console-home Free Plan widget
- [ ] Exact Free Plan expiration date it displays

## 2. Instance-type eligibility badge (ap-south-1, your account specifically)

Console → **EC2** → region switcher → **Asia Pacific (Mumbai)
ap-south-1** → **Launch an instance** → Instance type picker → look for
"Free tier eligible" next to `t4g.micro` and `t3.micro`. Leave without
clicking Launch.

**Still needed from you:**
- [ ] `t4g.micro`: eligible? (yes/no)
- [ ] `t3.micro`: eligible? (yes/no)

## 3. EC2 vCPU quota, ap-south-1

Console → **Service Quotas** → **Amazon EC2** → region = ap-south-1 →
**"Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances"**.
Need ≥ 2 vCPUs; a `t4g.micro`/`t3.micro` uses 2.

**Still needed from you:**
- [ ] Applied quota value shown

## 4. Pricing estimate - what I could and couldn't verify

I tried three approaches to get an authoritative ap-south-1 number
without your console:
- AWS's public bulk Price List API for `AmazonEC2`/ap-south-1: the file
  exceeds what my fetch tool can load (>10MB) - unusable directly.
- AWS's own pricing pages: render pricing tables via JavaScript, not
  present in the static HTML my fetch tool receives.
- Third-party aggregator sites (Vantage, CloudPrice, economize.cloud):
  returned a `t4g.micro` figure around **$0.0084/hour (~$6.13/month)**,
  but I could not confirm this specific figure was scoped to ap-south-1
  rather than a different baseline region some of these sites default to
  in search snippets - **do not treat this as verified**.
- Public IPv4: **$0.005/hour is confirmed** - AWS-wide flat rate since
  the Feb 2024 pricing change, not region-dependent, independently
  corroborated across multiple sources.
- gp3 EBS: a commonly-cited $0.08/GB-month figure appears repeatedly for
  US regions; I found no ap-south-1-specific confirmation.

**Important, newly-surfaced finding**: AWS billing for India-registered
accounts is typically handled through **AISPL** (Amazon Internet
Services Pvt. Ltd.), which can mean invoices in **INR**, not USD, plus
applicable **GST** on top of the listed USD-equivalent rates. This
doesn't change what resources get created, but it changes what your
actual invoice/credit-consumption numbers will look like - worth
confirming which billing entity your account is under (Billing →
Payment preferences, or the invoice currency shown on any existing
invoice) since the console will show the ground truth either way.

**Still needed from you** (both are public/unauthenticated - no AWS
login strictly required, though you're already logged in anyway):
- [ ] `calculator.aws` estimate for: `t4g.micro` (or `t3.micro`), Linux,
      on-demand, 730 hrs/month, ap-south-1 + gp3 12GB + 1 public IPv4,
      no EIP/NAT/LB/RDS
- [ ] OR the on-demand hourly rate shown directly on the EC2 console's
      **Instance Types** page while switched to ap-south-1 (shows your
      account's real rate/currency)

## 5. Billing/cost alert

Console → **Billing and Cost Management** → **Budgets** → **Create
budget** → Monthly cost budget, e.g. $5 threshold → email alert at
50/80/100%.

**Still needed from you:**
- [ ] Configured (yes/no)
- [ ] Threshold and notification channel used

---

## PHASE 1 STATUS: BLOCKED / OPEN

Not ready for Phase 2. Missing: items 1, 2, 3, 5 (all require your own
console - I have no way to check them), and item 4's number needs your
confirmation via the calculator or console before it can be trusted.
Nothing has been created in AWS. I will not suggest proceeding to Phase
2 until you've closed these out and confirm.
