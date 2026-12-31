# Proposal

This project proposes a complaint triage assistant for customer service agents at a retail bank, who currently read, categorise and route each complaint manually. A custom text classification model, trained and deployed on Amazon SageMaker, will predict the product category of an incoming complaint and recommend the responsible team. 

A managed foundation model on Amazon Bedrock will then generate a structured summary and handover note for agent review. The model will be trained on a subset of the publicly available CFPB Consumer Complaint Database, with fabricated PII added to test cases to demonstrate redaction before foundation model invocation. 

The solution will be hosted on AWS. A potential failure scenario is Amazon Bedrock becoming unavailable or returning an invalid summary, which would delay handovers. In this case, the complaint will still be routed using the classifier's prediction and flagged for a manually written summary.
