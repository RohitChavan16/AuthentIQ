

# AuthentIQ — Research

## Brief Overview of the Research

Topics:
1. Problem Scope and Existing Hiring Solutions
2. Project Authenticity and Repository Intelligence
3. Structured, Adaptive Technical Interviews
4. Evidence-Based Assessment and Candidate Ranking
5. Security, Fairness and Responsible AI
6. Local LLM Inference and System Reliability

---

## 1. Understanding the Problem Scope

References:
- HackerRank — Real-world repository assessments
- NACE — The Ghostwritten Candidate
- Additional independent research on AI-assisted software development

In my free time i usually read the articles or may be startup blogs or even technical ones, and i this read hacker rank article, Also i personally notice that companies are using the ai mainly for the resume match or to look for the genuine candidate by looking at their github repo for projects and for their problems solving skills thy look for the rating on platform like codeforces or leetcode, etc.
I also found that candidates can easily lie on their resume and sometimes it gets very difficult to caught them, this also includes things like faking the work experience or may be faking the project and so on, Hence currently for coding there lots of IDE are available also with palgarism checks and many things but if we look here for projects, we don't, recruiters needs somethings that they can actually verify that resume content along with their actual code and it's understanding, currently companies uses the ATS to check how relevent is the candidate to oru job description but it doesn't handle the case where the resume or skills mention are fake. 

so in simple words we should be evaluating the understanding and verify what ever the candidate says on resume and what he/she answers during the interview.

What recuiters say about it ?
https://www.naceweb.org/career-readiness/best-practices/the-ghostwritten-candidate-ai-fraud-auto-apply-and-the-fight-for-authentic-career-readiness

Hiring teams are losing the detection race: Nearly two-thirds of American managers believe job seekers are currently more skilled at faking it with AI than recruiters are at detecting it.

The Society for Industrial and Organizational Psychology (SIOP) identifies five important criteria for AI-based hiring assessments:
1. Fairness and absence of unjustified bias.
2. Job-related assessment content.
3. Prediction of relevant job performance.
4. Consistent assessment results.
5. Documentation that supports verification and auditing.
https://www.siop.org/wp-content/uploads/2024/12/SIOP-Statement-on-the-Use-of-Artificial-Intelligence.pdf?utm_source=chatgpt.com#page=2

More proof is active deception during interviews: Recruiters aren't just screening out bad resumes—91% of U.S. recruiters have spotted candidate deception of some form, and 65% of hiring managers have identified applicants actively trying to cheat with AI during the process:
- Reading from AI scripts during live interviews
- Hiding prompt injections in resumes to manipulate ATS scoring
- Using deepfakes during video interviews
- Using the fake(someone else's) Projects or vibe coded


## 2. Project Authenticity and Repository Intelligence

While researching i come up with some techniques that how the manual process works. Recruiters check for the github repo they try to see thier commits overall project duration, docs and readme, this is their first impression and currently it is very length as one needs to check this for every candidate. I also find that this is not sufficiant parameter to judge a candidate, hence i personally know and also i did some research and found that how AST and Tree sitter will help us to understand the code, along with this i also got to know about grpah based analysis and then pagerank and many such concepts. Graph analysis mainly helps us to identify the dependencies and connections whereas PageRank prioritises the important or maybe highly connected components. we can use these findings to generate project-specific interview questions.

Because of this our platform will have a proper understanding of the user project repo
Reference -> https://tree-sitter.github.io/tree-sitter/
https://git-scm.com/docs/git-log
https://git-scm.com/book/en/v2/Git-Internals-Git-Objects
https://storm.cis.fordham.edu/~gweiss/selected-papers/classic-pagerank-paper.pdf


## 3. Structured and Adaptive Technical Interviews

Now, to be honest this think actually came into my mind when i was brainstromming with claude and currently system are deterministic they expects the same words or phrase that is stored in thier database and if candidate doesn't use that word then it will ask follow up even thhought candidate said was technically right, i exprerienced this during internshalla ai interview. Asking questions based on predefined job-related competencies or more relevent to it is important. 

we must able to understand the different levels of technical understanding, project difficulty along with that candidates answers needs to be handle with proper care so that easy project or direct answer should not get benefit.
Technical knowledge at any cost should not be confused with English fluency or random technical jargons used. Short answers should not automatically receive lower scores hence understanding matters.


Reference: 
https://www.opm.gov/policy-data-oversight/assessment-and-selection/structured-interviews/
https://www.opm.gov/frequently-asked-questions/assessment-policy-faq/structured-interviews/how-do-i-create-structured-interview-questions/
https://www.opm.gov/policy-data-oversight/assessment-and-selection/structured-interviews/guide/

## 4. Evidence-Based Assessment and Candidate Ranking

LLM can hallucinate. we cannot just completely depend on the llm hence we need relevent evidence to prove whatever llm tells. I was reading below reference for this where important things was when to use llm and and when not. we can go with concept of Chain-of-Verification approach to reduce the Hallucination. 
LLMs can generate convincing but incorrect judgments due to hallucinations or may be due to incomplete context. Therefore, AI-generated assessments should be supported by traceable evidence, such as repository file paths, code locations and candidate answer excerpts. Also, a valid evidence reference does not automatically mean that the evidence semantically supports the claim. Systems should validate both reference correctness and relevance.

Candidate evaluation should consider ownership, technical understanding, design reasoning and job fit separately. When evidence is insufficient, an Inconclusive verdict is more appropriate than automatically accusing someone of dishonesty. This conservative approach reduces false accusations and avoids treating missing evidence as proof of misconduct.

Candidate ranking is multi-objective problem because candidates can also have different strengths across several competencies. Pareto dominance helps compare this candidates without hiding the trade-offs behind arbitrary weighted scores. ALso ranking can be represented as a directed graph, where Tarjan's strongly connected components algorithm identifies cycles also Kahn's topological sorting helps establish an ordering. Along with this deterministic tie-breaking makes results reproducible. Unlike an LLM-generated ranking, algorithmic ranking can follow explicit, testable rules using validated assessment data.

Reference : 
https://arxiv.org/html/2510.06265v2
https://www.opm.gov/policy-data-oversight/assessment-and-selection/structured-interviews/



## 5. Security, Fairness and Responsible AI

I found that AI systems face prompt injection attacks, both direct (malicious user instructions) and indirect (hidden instructions inside README files, source code or documents) hence we need to handle this. Such content tries to override system instructions or even can manipulate assessments. Therefore, repository contents and candidate answers must be treated as untrusted input. we can use techniques such as input sanitisation, instruction separation, access restrictions and output validation help reduce these risks.

Candidate privacy is equally important. Personal information such as names, emails and contact details should be protected through PII minimisation and secure data handling. Technical evaluation should focus maily on job-related knowledge rather than the accent, confidence or English fluency. Concise but technically correct answers should receive appropriate credit, while suspicious repository activity or inconsistent answers should not directly establish dishonesty.

Automated assessments do have limitations, including hallucinations, false contradictions and incomplete repository context. Important judgments should therefore have traceable supporting evidence, and uncertain cases should allow human review rather than relying entirely on automated decisions for fair system.

Reference:
https://genai.owasp.org/llmrisk/llm01-prompt-injection/
https://www.nist.gov/itl/ai-risk-management-framework


## 6. Local LLM Inference and System Reliability

One of the important is that running LLMs locally has become an important approach when applications require data privacy, offline execution, predictable infrastructure or to reduced dependency on external APIs. I got to know about llama.cpp which provides the lightweight CPU/GPU inference and supports GGUF models; Ollama simplifies local model management; vLLM focuses on high-throughput GPU serving using techniques such as PagedAttention and continuous batching; while Hugging Face Transformers provides the flexibility for a model experimentation, evaluation or may be integration. Deciding the choice, completely depends on available hardware, deployment complexity, latency and concurrency requirements. For resource-constrained environments, llama.cpp and GGUF provide a practical approach to running quantized models locally on my computer. NVIDIA's inference backend comparison, Hugging Face inference deployment.

So Model size and memory consumption are major challenges during local inference as per article and i can relate it. Quantization mostly reduces the precision of model weights or other parameters, for example from FP16 to INT8 or 4-bit representations, which reduces the memory requirements at the potential cost of some model accuracy.  we have different approaches including GPTQ, which uses approximate second-order information for post-training quantization, AWQ, which considers activation patterns to protect important weights, and bitsandbytes, which provides accessible 8-bit and 4-bit quantization. GGUF also supports multiple quantization formats, including Q4_K_M, which uses the mixed-precision 4-bit K-quantization. However, the model weights are only part of inference memory: context length, KV cache, temporary computation buffers and GPU layer offloading also affect memory consumption and performance hence this needs to be considered.

Another important challenge could be  reliability of model-generated outputs. Applications often require structured responses rather than unrestricted text, leading to approaches such as JSON Schema constrained generation, grammar-based decoding and validation libraries like Pydantic. However, syntactically valid JSON does not guarantee factual correctness or valid evidence references. Therefore, production systems must combine structured generation with schema validation, application-level checks, deterministic business rules or even conservative fallbacks. Hence, reliability should be evaluated at multiple levels: unit tests validate individual components, mock-model tests are to verify application behaviour, real-model experiments are to measure actual generation quality, and end-to-end tests assess the complete workflow. Some Useful metrics includes schema-validity rate, output consistecny, invalid-reference rate, fallback frequency, latency percentiles even throughput and GPU/RAM utilisation.

Reference: 
https://developer.nvidia.com/ai-apps-for-rtx-pcs/inference-backends
https://huggingface.co/docs/course/main/en/chapter2/8
https://github.com/ggml-org/llama.cpp
https://archive.docs.nvidia.com/nim/large-language-models/1.15.0/structured-generation.html

