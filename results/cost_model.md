# Cost per 1,000 active users (draft, 2026-12-17)

## Running cost per month
| Item | Cost | Source / note |
|---|---|---|
| Static hosting (Cloudflare Pages) | RM0 | "All plans come with unlimited sites, seats, requests, and bandwidth" https://www.cloudflare.com/products/pages ; free plan: 500 builds/month, 20,000 files, 25 MiB per file https://developers.cloudflare.com/pages/platform/limits |
| Model inference | RM0 | Runs in the visitor's browser (app/model.js). model.json is 345 KB, cached after the first visit. No server, no API calls |
| Payment processing (Stripe Malaysia, FPX) | 3% + RM1.00 per donation | Airwallex, 8 June 2026, citing stripe.com/en-my/pricing https://www.airwallex.com/my/blog/payment-gateway-fees-malaysia |
| Payment processing (DuitNow QR via TNG, approved NGO) | 0% | Approved NGOs keep a full MDR waiver from 2027-01-01 https://says.com/my/news/tng-ewallet-to-charge-merchants-fee-on-qr-payments |
| Donation ledger / webhook backend | RM0 | Cloudflare Workers free plan: 100,000 requests/day; D1 free: 100,000 rows written/day, 5 GB https://developers.cloudflare.com/workers/platform/pricing/ . 1,000 active users need a few hundred writes a day |

Fixed cost per 1,000 users is RM0 with what is sourced so far. The only cost that scales is the payment fee, and it scales with money raised, not with users.

## Per-donation margin (Stripe FPX)
| Gift | Fee | Reaches clinic |
|---|---|---|
| RM10 | RM1.30 | RM8.70 (87%) |
| RM50 (median priced ask is RM180) | RM2.50 | RM47.50 (95%) |
| RM180 | RM6.40 | RM173.60 (96.4%) |
Break-even: any gift above RM1.03 nets positive. With DuitNow QR for an approved NGO, 100% reaches the clinic.

## Funds raised per 1,000 users (scenario, Medium strength)
Assumptions: 1% of website visitors become donors (M+R Benchmarks via Fundraise Up, 2025, US data: https://fundraiseup.com/blog/average-conversion-nonprofit/ ); gift = the app's default RM50 button (our design choice, below US averages of $76 mobile / $145 desktop, M+R 2025 https://www.2025.mrbenchmarks.com/website-performance.html ).
| | Per month, 1,000 active users |
|---|---|
| Donors (1%) | 10 |
| Donations at RM50 | RM500 |
| Sponsor 1:1 match on matched asks (upper bound) | up to RM500 |
| Payment fees (Stripe FPX, 3% + RM1 each) | RM25 |
| Hosting, inference, backend | RM0 |
| Net to clinics | RM475 to RM975 |
Sensitivity (donations only): 0.5% conversion gives RM250; 3% gives RM1,500. US conversion data; no Malaysian benchmark found yet.

## Human operating time per 1,000 active users (assumptions, not measured)
| Task | Volume per month | Time | Hours |
|---|---|---|---|
| Review duplicate flags | 100 new asks (assume 1 in 10 users is a rescuer) x 8% flag rate (CLM-16, upper bound) = 8 | 5 min each | 0.7 |
| Clinic marks line items done (clinic staff, in its own login) | about 10 funded asks x 2 lines | 1 min each | 0.3 (clinic side) |
| Monthly sponsor report | 1 | 30 min (dashboard export) | 0.5 |
At volunteer time this is about 1.5 hours a month per 1,000 users. Paid at RM15/hour it would be about RM23.

## Net to clinics with a partly used match
Donations RM500 (1% conversion, RM50 gift); match applies only to matched asks. Match used 0% / 50% / 100%: RM0 / RM250 / RM500. Payment fees about RM25 on donations (match transfers are a single monthly bank transfer). Net to clinics: RM475 / RM725 / RM975.
