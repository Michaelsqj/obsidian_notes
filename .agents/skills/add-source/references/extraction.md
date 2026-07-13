# Source extraction rules

Use the strongest primary source available. Keep fields empty rather than inferring facts from weak evidence.

## Paper

Prefer the publisher or DOI landing page for publication metadata and arXiv for preprint metadata. Record ordered creators, year, canonical URL, DOI, and arXiv ID when available. Use `source_id` in the form `firstauthor-year-keyword`.

## Repository

Use the canonical repository URL. Read the repository description, README, license, and releases when available. Treat the repository owner or organization as a creator only when the page supports that attribution. Use `github-owner-repository` for GitHub source IDs.

## Blog or website

Prefer the page's canonical URL. Record the displayed author or organization and publication date only when present. Remove tracking parameters from the URL. Use `domain-year-short-slug` when the year is known and `domain-short-slug` otherwise.

## Documentation

Capture the documentation work or site named by the user, not every linked page. Record the maintaining project or organization when clearly stated. Use a canonical documentation landing page when possible.

## Dataset

Prefer the dataset's official landing page, registry record, or DOI. Record creators, release year, license, and DOI when present.

## Video or course

Use the canonical platform URL. Record the presenter, channel, institution, or course owner only when displayed by the source.

## Initial note content

When content is accessible, optionally copy or paraphrase a concise official description under Source-provided description and make its origin clear. Do not answer the comprehension test, judgment, connections, verdict, or Done gate. Those sections exist to grill the user after reading and must remain user-owned.
