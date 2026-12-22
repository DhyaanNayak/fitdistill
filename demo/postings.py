"""Each block pairs five titles per category with five eligibility statements.

The last block holds out both titles and statement wording. These deliberately
balanced examples illustrate the pipeline, not the distribution of real jobs.
"""

from dataclasses import dataclass

from eval.common import TARGETS


@dataclass(frozen=True)
class Posting:
    title: str
    role: str | None
    description: str
    eligibility: str


TITLES = {
    "AI Engineer": [
        "AI Engineer", "Machine Learning Engineer", "Applied AI Developer", "ML Engineer", "LLM Engineer",
        "AI Platform Engineer", "Applied Machine Learning Engineer", "Senior ML Engineer", "LLM Developer", "AI Research Engineer",
        "AI Applications Engineer", "Machine Learning Developer", "ML Platform Engineer", "LLM Systems Engineer", "Senior AI Engineer",
        "AI Systems Developer", "Machine Learning Platform Engineer", "Applied ML Engineer", "LLM Applications Engineer", "Generative AI Developer",
    ],
    "GTM Engineer": [
        "GTM Engineer", "Sales Automation Engineer", "Revenue Systems Engineer", "CRM Developer", "Growth Engineer",
        "GTM Systems Developer", "Revenue Automation Engineer", "CRM Engineer", "Growth Automation Engineer", "Sales Systems Developer",
        "Senior GTM Engineer", "CRM Automation Developer", "Revenue Platform Engineer", "Growth Systems Engineer", "Sales Automation Developer",
        "GTM Platform Engineer", "Sales Systems Engineer", "CRM Automation Engineer", "Revenue Systems Developer", "Growth Platform Developer",
    ],
    None: [
        "Civil Engineer", "Product Designer", "Technical Writer", "Office Manager", "Payroll Analyst",
        "Backend Developer", "Network Engineer", "Sales Manager", "Finance Analyst", "Product Manager",
        "Software Engineer", "Graphic Designer", "Recruiter", "Account Manager", "Security Analyst",
        "Database Administrator", "Sales Director", "Mechanical Engineer", "AI Product Manager", "Revenue Analyst",
    ],
}

STATEMENTS = {
    "uk_sponsorship": [
        "We offer UK visa sponsorship.", "UK visa sponsorship is available for this role.",
        "Our London team offers UK visa sponsorship.", "We can arrange UK visa sponsorship in Bristol.",
    ],
    "remote_global": [
        "Work remotely from anywhere worldwide.", "Remote work is open worldwide.",
        "We hire worldwide for remote work.", "Work from any location worldwide.",
    ],
    "intl_sponsor_or_relocation": [
        "We offer relocation support to Berlin.", "Relocation support to Toronto is available.",
        "We provide relocation support to Amsterdam.", "Our Tokyo team provides relocation support.",
    ],
    "not_eligible": [
        "Existing work authorization required.", "Existing work authorization is mandatory.",
        "Applicants must have existing work authorization.", "Only applicants with existing work authorization qualify.",
    ],
    "unknown": [
        "Join our new team this spring.", "Our team holds weekly meetings.",
        "The team works flexible hours.", "Our team meets on Fridays.",
    ],
}


def postings() -> tuple[list[Posting], list[Posting]]:
    train, test = [], []
    for role in (*TARGETS, None):
        for i, title in enumerate(TITLES[role]):
            block, index = divmod(i, len(STATEMENTS))
            label = tuple(STATEMENTS)[index]
            split = test if block == 3 else train
            split.append(Posting(title, role, STATEMENTS[label][block], label))
    return train, test
