# Cost Safety (Phase 9)

Numbers marked `<VERIFY>` must come from your Phase 1 findings /
AWS's current pricing pages - do not treat anything below as a
guaranteed rate.

## Recurring costs while the instance exists

| Item | Rate | Notes |
|---|---|---|
| EC2 instance (t4g/t3/t2.micro) | `<VERIFY hourly rate for your region>` | $0 if within free tier; otherwise accrues continuously while running, stopped or not (a *stopped* instance still bills for its EBS volume, just not compute) |
| EBS volume (12 GB gp3) | `<VERIFY $/GB-month>` | Bills even while the instance is stopped |
| Public IPv4 | `<VERIFY $/hour>` | Bills whenever the instance has one attached, running or stopped |
| Data transfer out | Free allowance then `<VERIFY $/GB>` | Negligible at this request volume |

## Before you start it running unattended

1. **Set a billing alarm.** Console → Billing → **Budgets** → create a
   budget (e.g. $5) with an email alert at 50%/80%/100%. This is the
   single most important safety net here - do this before anything else
   in Phase 2.
2. **Stop, don't just leave, the instance between demo sessions** if
   you're not confident about your credit runway - `aws ec2 stop-instances
   --instance-ids <id>` halts compute billing (EBS/IP charges continue at
   their own small rate).
3. **Terminate entirely** (`aws ec2 terminate-instances`) once Stage 2B
   is done and you don't need this specific instance anymore - don't
   leave a demo box running indefinitely by habit.

## Expected demo usage

A handful of `/execute` calls per test session, each running a
short-lived container for well under the 45s hard timeout - this is
negligible compute time. The dominant cost driver, if any, is simply
**how many hours the instance sits running**, not request volume.
