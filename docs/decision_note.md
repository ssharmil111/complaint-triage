# S.Sharmilendran_268405T: Technical decision note: bank complaint triage

**Use case.** Agents at a retail bank read, sort and route complaints by hand. A custom model predicts the product category and team. A foundation model then drafts a handover note. An agent always makes the final decision.

**Architecture.** AWS hosts everything in Mumbai (`ap-south-1`). SageMaker Pipelines trains and evaluates, Model Registry holds versions, and a separate GitHub Actions workflow deploys. The endpoint is serverless, so there is no compute charge while idle. GitHub uses short-lived OIDC credentials limited to this repository's `main` branch, so no AWS keys are stored there.

**Model and data.** The model is TF-IDF with logistic regression, trained on 8,870 public CFPB complaints in six classes. Duplicates are removed, and complaints that share a template stay on one side of the split. In three-fold cross-validation it scored a macro F1 of 0.876, against 0.860 for untuned XGBoost, and trained far faster.

**Registration and release criteria.** Both limits were set before training. Macro F1 must be at least 0.80 so all classes count equally, and every class recall at least 0.70 so no team's complaints are neglected. A model that passes is registered as pending. A person reviews its metrics and approves it, and only approved versions can be deployed. A model trained on shuffled labels was rejected both locally and in the cloud pipeline.

**Foundation model safety.**
- *Before the call:* local rules mask known customer details, names introduced by phrases such as "an agent named", and email, phone, card, NIC and account patterns. A version-pinned Bedrock guardrail then checks for remaining names and addresses. In live testing the guardrail alone missed a less common name, which is why the local name rule was added. If the guardrail is unavailable, the model is not called.
- *After the call:* the reply must match a strict JSON schema, and every number in it must appear in the complaint. Rules and a second guardrail block promises, legal advice, abuse and leaked identifiers. Blocked text is never shown.
- *Live evaluation:* on 20 synthetic complaints, none of 44 personal details reached the model, all 20 replies passed validation first time, 7 of 7 unsafe test notes were blocked and 4 of 4 safe notes were allowed. One low-confidence case went to manual review.

**Failure handling.** Calls have timeouts and at most two attempts. If Bedrock fails, the complaint is still routed, without a note. If the classifier fails or its confidence is below 0.60, the complaint goes to Manual Triage. Invalid replies get one retry, then manual review.

**Rollback.** Run the deployment workflow with the previous approved version number. SageMaker keeps the old version serving until the new one is healthy. The workflow then verifies the rollback: it traces the endpoint back to its registry version, sends three signed test requests and confirms that an unsigned request gets HTTP 403. Finally, the faulty version is marked Rejected so it cannot be redeployed. I rehearsed this live from version 2 to version 1, and every check passed.

**Limitations.** The test set is roughly balanced, while real complaints are mostly about credit reporting, so live results will differ. The data is from the US. The SageMaker role uses a broad AWS managed policy, which should be narrowed for production. The safety evaluation is small and self-written, so masking could still miss unusual names.
