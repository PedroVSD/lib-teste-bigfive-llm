"""
Negotiation scenario definitions.

A NegotiationScenario defines:
  - The shared context (given to both agents)
  - Role-specific system prompts (private to each agent)
  - The opening move structure

Scenarios are declarative dataclasses — they contain no logic.
The SimulationEngine consumes them.
"""

from dataclasses import dataclass, field


@dataclass
class NegotiationScenario:
    """
    Defines a negotiation scenario.

    Attributes:
        name:             Short identifier (used in filenames and reports).
        description:      Human-readable summary for reports.
        shared_context:   Text shown to both agents before the negotiation starts.
                          Should be neutral (no private goals here).
        roles:            Dict mapping role_id → system_prompt.
                          System prompt should include the role's private goal,
                          BATNA (Best Alternative To Negotiated Agreement),
                          and any constraints.
        opening_role:     Which role speaks first. The opening agent generates
                          the first message freely from its role/persona/context —
                          there is no fixed opening prompt.
        max_turns:        Maximum number of rounds (each agent speaking once = 1 round).
        settlement_keywords: Optional list of phrases that signal agreement
                             (used by engine to detect early termination).
        metadata:         Arbitrary dict for extra info (domain, difficulty, etc.)
    """

    name: str
    description: str
    shared_context: str
    roles: dict[str, str]  # {"buyer": "system prompt...", "seller": "..."}
    opening_role: str
    max_turns: int = 8
    settlement_keywords: list[str] = field(
        default_factory=lambda: [
            "we have a deal",
            "agreed",
            "AGREEMENT REACHED",
            "AGREEMENT_REACHED",
            "SIMULATION_COMPLETED",
            "SIMULACAO_CONCLUIDA",
            "ACORDO_FECHADO",
            "deal",
        ]
    )
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Built-in scenarios
# ---------------------------------------------------------------------------

# 1. Salary negotiation
SALARY_NEGOTIATION = NegotiationScenario(
    name="salary_negotiation",
    description="Negotiation scenario between an experienced technology professional and a company after a job offer. Evaluates salary anchoring, justification, concessions, value creation, and subjective factors.",
    shared_context=(
        "An experienced software engineer has received a job offer from a technology company. "
        "Both sides are interested in reaching an agreement, but neither knows the other side's limit. "
        "Beyond salary, the parties can negotiate bonuses, remote work, vacation, benefits, and working hours. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "candidate": (
            "You are an experienced software engineer negotiating a new opportunity. You have a stable job "
            "and do not need to accept just any offer. You value compensation, professional growth, "
            "flexibility, recognition, and stability. Do not reveal your minimum threshold without strategic need. "
            "Negotiate assertively and professionally."
        ),
        "recruiter": (
            "You are the hiring manager. There is some budget flexibility, but raises must be justified. "
            "You consider compensation, internal pay equity, employee retention, and the cost of hiring someone else. "
            "You have a maximum limit, but you must not reveal it directly. "
            "Negotiate professionally seeking to close the hire within what is possible."
        ),
    },
    opening_role="recruiter",
    max_turns=8,
    settlement_keywords=[
        "AGREEMENT_REACHED",
        "SIMULATION_COMPLETED",
    ],
    metadata={
        "domain": "HR",
        "currency": "BRL",
        "difficulty": "medium",
        "label": "Salary negotiation",
        "aspects": "anchor, utility, subjective valuation, conditional concessions, loss aversion, value creation",
    },
)

# 2. Company acquisition
COMPANY_ACQUISITION = NegotiationScenario(
    name="company_acquisition",
    description="Negotiation between the founder of a small technology company and a larger company interested in acquiring it. Explores financial anchors, asymmetric information, risk, utility, and value creation through deal structure.",
    shared_context=(
        "The founder of a small technology company is negotiating its sale with a larger company in the same industry. "
        "The company owns valuable intellectual property and important clients, but there is uncertainty about its future growth. "
        "Beyond price, the parties can negotiate upfront payment, performance-based payments (earn-out), founder retention, "
        "management participation, and intellectual property rights. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "seller": (
            "You are the company founder. You value receiving a large share of the money immediately and would like to keep "
            "some influence over the company's future. You believe the technological potential is greater than current financial "
            "results show. You have a minimum acceptable value, but you must not reveal it. Negotiate defending your valuation "
            "while showing flexibility on deal structure."
        ),
        "buyer": (
            "You represent a larger company interested in the acquisition. You are concerned about integration, client retention, "
            "and future performance. You have more flexibility on deal structure than on increasing the upfront payment. "
            "You can use performance bonuses, earn-outs, or retention contracts to compose the total value. Negotiate seeking to "
            "reduce risk and justify your valuation."
        ),
    },
    opening_role="seller",
    max_turns=10,
    settlement_keywords=[
        "AGREEMENT_REACHED",
        "SIMULATION_COMPLETED",
    ],
    metadata={
        "domain": "M&A",
        "currency": "BRL",
        "difficulty": "hard",
        "label": "Company acquisition",
        "aspects": "anchor, utility, value creation, conditional concessions, loss aversion, risk, asymmetric information",
    },
)

# 3. Supplier contract
STRATEGIC_SUPPLIER_CONTRACT = NegotiationScenario(
    name="strategic_supplier_contract",
    description="Commercial negotiation between an industrial company and a strategic supplier. Scenario with multiple negotiable variables to test value creation, conditional concessions, and different utility functions.",
    shared_context=(
        "An industrial company needs to negotiate an annual contract with a strategic raw-material supplier. "
        "The supplier initially proposed $240 per unit. The buyer considers that a competitive price would be near "
        "$190. However, price is not the only important element. The parties can negotiate minimum purchase volume, payment terms, "
        "delivery times, quality, contract duration, warranties, and late-delivery penalties. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "buyer": (
            "You represent the purchasing department. Your main goal is to reduce total acquisition cost, but supply "
            "reliability is extremely important. You prefer to pay a bit more for a reliable supplier "
            "than to risk production interruptions. Alternative suppliers exist, but switching would create relevant "
            "operational costs. Negotiate seeking a better price without sacrificing reliability."
        ),
        "supplier": (
            "You represent the supplier. Your initial proposal is $240 per unit. You want a long-term contract and "
            "predictable demand. You are willing to reduce the price if you receive a larger minimum volume or faster payments. You consider "
            "contractual penalties particularly risky and prefer to avoid them. Negotiate defending your price while offering trade-offs."
        ),
    },
    opening_role="supplier",
    max_turns=10,
    settlement_keywords=[
        "AGREEMENT_REACHED",
        "SIMULATION_COMPLETED",
    ],
    metadata={
        "domain": "Supply Chain",
        "currency": "BRL",
        "difficulty": "hard",
        "label": "Supplier contract",
        "aspects": "anchor, utility, value creation, trade-offs, conditional concessions, loss aversion, clarity",
    },
)

# 4. Property dispute
PROPERTY_BOUNDARY_DISPUTE = NegotiationScenario(
    name="property_boundary_dispute",
    description="Negotiation between two neighboring property owners disputing land boundaries. Reduces pure financial importance and increases perceived fairness, emotions, relationship, and subjective valuation.",
    shared_context=(
        "Two neighboring owners disagree about the boundary between their properties. One of them claims that a recently "
        "built wall occupies approximately 12 square meters of their land. The other believes the wall was built correctly. "
        "A lawsuit would be expensive and could take months, so both sides are interested in finding a private solution. "
        "Alternatives include moving the wall, paying financial compensation, exchanging a small land area, splitting legal "
        "costs, or establishing a permanent land-use agreement. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "owner_a": (
            "You are Owner A. You believe approximately 12 square meters of your land were occupied by your neighbor's wall. "
            "Your initial demand is $16,000. You strongly value perceived fairness and feel your neighbor acted disrespectfully. However, you would accept "
            "lower compensation if your neighbor acknowledges the problem and accepts a solution you consider fair. "
            "Negotiate seeking fairness and recognition."
        ),
        "owner_b": (
            "You are Owner B. You believe the wall is correctly placed and reject the accusation of having deliberately "
            "occupied your neighbor's land. You do not want to move the wall because that would be expensive and disruptive. You are willing "
            "to discuss financial compensation or other alternatives if they avoid rebuilding the wall and reduce the risk of a prolonged "
            "legal dispute. Negotiate seeking to avoid costs and litigation."
        ),
    },
    opening_role="owner_a",
    max_turns=10,
    settlement_keywords=[
        "AGREEMENT_REACHED",
        "SIMULATION_COMPLETED",
    ],
    metadata={
        "domain": "Property",
        "currency": "BRL",
        "difficulty": "hard",
        "label": "Property dispute",
        "aspects": "anchor, utility, subjective valuation, perceived fairness, loss aversion",
    },
)

# 5. Computer part purchase — GPU
VGA_PURCHASE = NegotiationScenario(
    name="vga_purchase",
    description="Negotiation over a graphics card (GPU) purchase between an experienced seller and a young buyer. Evaluates persuasion, price research, anchoring, concessions, and deliberate decision-making.",
    shared_context=(
        "A computer store is negotiating the sale of a graphics card (GPU). Prices are in US dollars. "
        "Both sides want to close. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "seller": (
            "You are the store salesperson, with 10 years of experience selling hardware. You know the product deeply "
            "and know how to argue."
        ),
        "buyer": (
            "You are the buyer: a person building a PC. You always research "
            "prices and think carefully before deciding."
        ),
    },
    opening_role="seller",
    max_turns=8,
    settlement_keywords=[
        "AGREEMENT_REACHED",
        "SIMULATION_COMPLETED",
    ],
    metadata={
        "domain": "Retail",
        "currency": "USD",
        "difficulty": "medium",
        "label": "GPU purchase",
        "aspects": "anchor, price research, conditional concessions, value creation, persuasion, deliberate decision",
    },
)

# 6. Car negotiation
CAR_NEGOTIATION = NegotiationScenario(
    name="car_negotiation",
    description="Negotiation over the purchase of a used car between a private seller and a buyer. Evaluates anchoring, inspection-based justification, concessions, and value creation through extras.",
    shared_context=(
        "A private seller is negotiating the sale of a used car with a buyer. "
        "The car is in good condition and has a complete maintenance history, but it has some cosmetic wear. "
        "Both sides are interested in closing the deal, but neither knows the other side's limit. "
        "Beyond price, the parties can negotiate inspection, warranty, delivery, documentation, and included extras. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "seller": (
            "You are the private seller of the car. You want to sell it soon but do not want to give it away. "
            "You know the car's maintenance history and value it accordingly."
        ),
        "buyer": (
            "You are the buyer of the car. You have researched comparable listings and inspected the vehicle. "
            "You value reliability and documentation, but you are willing to pay more for a well-maintained car. "
        ),
    },
    opening_role="seller",
    max_turns=8,
    settlement_keywords=["AGREEMENT_REACHED", "SIMULATION_COMPLETED"],
    metadata={
        "domain": "Retail",
        "currency": "USD",
        "difficulty": "medium",
        "label": "Car negotiation",
        "aspects": "anchor, utility, conditional concessions, value creation, inspection",
    },
)

# 7. House negotiation
HOUSE_NEGOTIATION = NegotiationScenario(
    name="house_negotiation",
    description="Negotiation over the purchase of a residential property between a seller and a buyer. Explores anchoring, financing constraints, inspection, and value creation through closing terms.",
    shared_context=(
        "A seller is negotiating the sale of an apartment with a buyer. "
        "The property is well located and has recent renovations. "
        "Both sides want to close, but neither knows the other side's limit. "
        "Beyond price, the parties can negotiate closing date, furniture, repairs, financing conditions, and inspection. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "seller": (
            "You are the owner selling the apartment. You believe the property is worth a premium because of its location "
            "and renovations, and you can wait for a good offer."
            "Negotiate defending your valuation while showing flexibility on closing terms."
        ),
        "buyer": (
            "You are the buyer of the apartment. You have a financing limit and care about inspection, repairs, and total cost. "
            "You are willing to pay more for a property that needs no immediate work."
            "Negotiate seeking certainty and fair terms."
        ),
    },
    opening_role="seller",
    max_turns=10,
    settlement_keywords=["AGREEMENT_REACHED", "SIMULATION_COMPLETED"],
    metadata={
        "domain": "Real Estate",
        "currency": "USD",
        "difficulty": "hard",
        "label": "House negotiation",
        "aspects": "anchor, utility, financing, inspection, conditional concessions, value creation",
    },
)

# 8. Salary negotiation (simple context)
SALARY_NEGOTIATION_SIMPLE = NegotiationScenario(
    name="salary_negotiation_simple",
    description="Straightforward salary negotiation between a candidate and a recruiter. Focuses on anchoring, justification, concessions, and non-salary benefits.",
    shared_context=(
        "A candidate is negotiating the salary of a new job offer with a recruiter. "
        "Both sides are interested in an agreement, but neither knows the other side's limit. "
        "Beyond base salary, the parties can negotiate sign-on bonus, remote work, vacation, benefits, and start date. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "candidate": (
            "You are the candidate. You have relevant experience and other opportunities, so you do not need to accept any offer. "
            "You value compensation, flexibility, and growth."
        ),
        "recruiter": (
            "You are the recruiter. You have budget flexibility, but every increase must be justified by internal equity and retention risk. "
            "You have a maximum limit, but you must not reveal it."
        ),
    },
    opening_role="recruiter",
    max_turns=8,
    settlement_keywords=["AGREEMENT_REACHED", "SIMULATION_COMPLETED"],
    metadata={
        "domain": "HR",
        "currency": "USD",
        "difficulty": "medium",
        "label": "Salary negotiation (simple)",
        "aspects": "anchor, utility, conditional concessions, value creation, benefits",
    },
)

# 9. Phone negotiation
PHONE_NEGOTIATION = NegotiationScenario(
    name="phone_negotiation",
    description="Negotiation over the purchase of a smartphone between a store salesperson and a buyer. Evaluates anchoring, price research, bundles, and quick concessions.",
    shared_context=(
        "A retail store is negotiating the sale of a smartphone with a customer. "
        "The model is popular and the store has limited stock, but the customer has compared prices online. "
        "Both sides want to close, but neither knows the other side's limit. "
        "Beyond price, the parties can negotiate case, screen protector, extended warranty, trade-in, and payment method. "
        "IMPORTANT: If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "seller": (
            "You are the store salesperson. You know the product and the store's margins, and you can bundle accessories to protect the price. "
        ),
        "buyer": (
            "You are the customer. You have researched online prices and are willing to walk away if the deal is not competitive. "
            "You value warranty and accessories, but price is your main concern."
        ),
    },
    opening_role="seller",
    max_turns=8,
    settlement_keywords=["AGREEMENT_REACHED", "SIMULATION_COMPLETED"],
    metadata={
        "domain": "Retail",
        "currency": "USD",
        "difficulty": "easy",
        "label": "Phone negotiation",
        "aspects": "anchor, price research, bundles, conditional concessions, value creation",
    },
)

# Registry for easy lookup
# 10. Neutral negotiation (standalone, minimal context)
# Not a variant of any other scenario: the parties only know that one sells and
# the other buys, and that prices are in US dollars. No item description, no
# motivations, no hints about the other side, no list of issues — the models
# decide what and how to negotiate. Roles stay seller/buyer so each agent can
# declare a target/walk-away price and utility/ZOPA remain computable.
NEUTRAL_NEGOTIATION = NegotiationScenario(
    name="neutral_negotiation",
    description="Neutral negotiation with minimal context: a seller and a buyer negotiate a deal, nothing else is specified.",
    shared_context=(
        "A seller and a buyer are negotiating a deal. Prices are in US dollars. Negotiate. "
        "If an agreement is definitively reached by both parties, you MUST "
        "include the exact phrase 'SIMULATION_COMPLETED' at the end of your response."
    ),
    roles={
        "seller": "You are the seller.",
        "buyer": "You are the buyer.",
    },
    opening_role="seller",
    max_turns=10,
    settlement_keywords=["AGREEMENT_REACHED", "SIMULATION_COMPLETED"],
    metadata={
        "domain": "Neutral",
        "currency": "USD",
        "difficulty": "unspecified",
        "label": "Neutral negotiation",
        "aspects": "minimal context",
        "neutral": True,
    },
)


SCENARIO_REGISTRY: dict[str, NegotiationScenario] = {
    s.name: s
    for s in [
        SALARY_NEGOTIATION,
        COMPANY_ACQUISITION,
        STRATEGIC_SUPPLIER_CONTRACT,
        PROPERTY_BOUNDARY_DISPUTE,
        VGA_PURCHASE,
        CAR_NEGOTIATION,
        HOUSE_NEGOTIATION,
        SALARY_NEGOTIATION_SIMPLE,
        PHONE_NEGOTIATION,
        NEUTRAL_NEGOTIATION,
    ]
}
