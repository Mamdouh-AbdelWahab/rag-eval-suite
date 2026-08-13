# FairQuote Product Summary

## Overview
FairQuote is ShieldAI's flagship consumer auto insurance product. Unlike traditional insurers that rely heavily on credit scores, zip codes, and demographic proxies, FairQuote prices policies based on actual driving behavior and vehicle safety.

## How It Works

### Data Collection
Policyholders install the FairQuote mobile app, which collects:
- GPS driving data (speed, acceleration, braking, cornering)
- Phone usage while driving
- Time of day patterns
- Mileage
- Vehicle safety ratings (IIHS, NHTSA)
- Maintenance records (via Carfax integration)

### AI Pricing Model
The FairQuote algorithm uses a gradient-boosted ensemble model trained on 2.3 million policy-years of data. Key features:
- **Driving Score** (0-100): Composite of hard braking, speeding, and distracted driving events
- **Vehicle Safety Score**: Based on crash test ratings and active safety features
- **Mileage Factor**: Low-mileage drivers receive significant discounts
- **Weather Adjustment**: Premiums adjust based on local weather risk (hail, flood, ice)

### Privacy Guarantee
All driving data is anonymized within 90 days of policy cancellation. Customers can opt out of telematics and receive a standard rate instead (typically 15-20% higher).

## Pricing Tiers

| Tier | Monthly Premium | Features |
|------|----------------|----------|
| Essential | $89/month | Basic liability + collision, telematics required |
| Preferred | $129/month | Comprehensive coverage, roadside assistance, rental car |
| Premium | $179/month | All Preferred features + accident forgiveness, new car replacement |

## 2025 Roadmap
- Q1: Launch usage-based insurance (pay-per-mile) pilot
- Q2: Integrate with Tesla, Rivian, and Lucid native APIs
- Q3: Expand to motorcycle and RV coverage
- Q4: Launch in Canada (Ontario and British Columbia)