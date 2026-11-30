# Healthcare SLM - Deployment Report

## Deployment Details

- Date: 30 November 2026
- Hosting: Cloudflare Quick Tunnel
- Application: Streamlit
- Backend: Python and PyTorch
- Hardware: Apple M4, 16 GB Unified Memory
- Processing Device: MPS
- Additional Hosting Cost: INR 0
- Deployment Type: Temporary Online Research Demo

## Verification Results

| Test | Status | Inference Time |
|---|---|---|
| Online Dashboard | Passed | N/A |
| Abbreviation Resolver | Passed | 0.578 sec |
| English Simplification | Passed | 1.452 sec |
| Hindi Inference | Passed | 3.791 sec |
| Hindi Translation Quality | Failed | N/A |
| OD Safety Screening | Passed | N/A |
| Mobile Accessibility | Passed | N/A |

## Deployment Limitations

- MacBook must remain powered on.
- Internet connection is required.
- Public URL may change after tunnel restart.
- Permanent hosting is not configured.
- Long-term connection stability is not verified.
- Hindi translation quality requires improvement.
- Clinical accuracy is not independently validated.
- Public tunnel does not provide authentication.
- Dedicated 8 GB GPU compatibility is not verified.

## Clinical Safety

This application is an academic research prototype.
It is not approved for patient care.
All predictions require clinician review.
Only synthetic clinical examples should be used.

## Conclusion

Temporary online deployment was successful.
Abbreviation resolution, English simplification,
Hindi inference and safety screening were tested.
Hindi translation quality remains a limitation.
