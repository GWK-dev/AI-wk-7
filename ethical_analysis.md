# AI Ethics Assignment - Theoretical Analysis

## Part 1: Short Answer Questions

### Q1: Define algorithmic bias and provide two examples

**Algorithmic Bias**: Systematic and repeatable errors in computer systems that create unfair outcomes, privileging one arbitrary group of users over others.

**Examples:**
1. **Hiring Algorithms**: Amazon's recruiting tool penalized female candidates because it was trained on predominantly male resumes
2. **Facial Recognition**: Higher error rates for darker-skinned individuals due to underrepresentation in training data

### Q2: Explain transparency vs explainability in AI

**Transparency**: Making the AI system's operations, data sources, and decision-making processes visible and understandable to stakeholders.

**Explainability**: The ability to articulate how an AI model arrived at a specific decision in terms that humans can understand.

**Both are important because:**
- Transparency builds trust and enables accountability
- Explainability helps users understand and challenge decisions
- Together they enable regulatory compliance and ethical deployment

### Q3: How GDPR impacts AI development in the EU

GDPR impacts AI development through:
- **Right to Explanation**: Users can demand explanations for automated decisions
- **Data Minimization**: Limits data collection to what's strictly necessary
- **Purpose Limitation**: Data can only be used for specified purposes
- **Right to Erasure**: Users can request deletion of their data
- **Privacy by Design**: Requires building privacy protections into systems

## Part 2: Ethical Principles Matching

A) Justice → Fair distribution of AI benefits and risks
B) Non-maleficence → Ensuring AI does not harm individuals or society  
C) Autonomy → Respecting users' right to control their data and decisions
D) Sustainability → Designing AI to be environmentally friendly

## Part 3: Case Study Analysis

### Case 1: Biased Hiring Tool

**Source of Bias**: Training data consisted predominantly of male applicants' resumes, causing the model to associate male characteristics with success.

**Three Fixes:**
1. **Data Augmentation**: Actively collect and include more female applicant data
2. **Bias Detection**: Implement regular fairness audits using metrics like demographic parity
3. **Feature Engineering**: Remove gender-correlated features and use gender-blind representations

**Fairness Metrics:**
- Demographic parity ratio
- Equal opportunity difference
- Predictive rate parity

### Case 2: Facial Recognition in Policing

**Ethical Risks:**
- Wrongful arrests and convictions
- Reinforcement of existing societal biases
- Chilling effect on freedom of assembly
- Mass surveillance concerns

**Policy Recommendations:**
1. Mandatory accuracy requirements across demographic groups
2. Independent third-party audits
3. Clear protocols for human review of AI suggestions
4. Transparency about system limitations and error rates