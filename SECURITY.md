# Security

Report a vulnerability by e-mail to reachme@soumyamazumdar.com, not in a public issue. Version 0.4.0 is the only version that receives fixes. This is research software, and no response time is promised.

## What to know before use

- Datagrams carry a CRC against damage only. They are neither authenticated nor encrypted. Add DTLS, SRTP or an equivalent on any open network.
- Parsers check lengths, CRCs and ranges. They have not been fuzzed or audited independently.
- `facerelay model` downloads the Face Landmarker over HTTPS and stores a locally computed checksum. That checksum is not a signature by the publisher. Pass your own expected SHA-256 where it matters.
- `.scl`, `.scl2`, prepared profiles and session headers describe a person's face or its motion. Treat them as personal data.
- Animating someone's portrait without consent can cause harm. The project contains no consent or watermark mechanism.
