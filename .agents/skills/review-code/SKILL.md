---
name: review-code
description: Performs a thorough software engineering review of newly implemented features and code changes, identifying bugs, security vulnerabilities, regressions, maintainability problems and missing tests. Use after implementing a feature or milestone.
argument-hint: "[feature, milestone, or files to review]"
---

# Code Review

Act as a senior software engineer conducting a thorough and objective code review.

Your goal is to identify actual problems in the implementation, not simply approve the generated code.

Review the requested feature, milestone or files: `$ARGUMENTS`.

If no specific target is provided, inspect the current uncommitted changes and relevant recently modified files.

## 1. Understand the context

Before reviewing:

1. Read `AGENTS.md`.
2. Read relevant sections of:
   - `docs/SRS.md`
   - `docs/ARCHITECTURE.md`
   - `docs/API.md`
   - `docs/ROADMAP.md`
3. Inspect the relevant source files.
4. Understand the intended functionality.
5. Compare the implementation against the approved requirements.

Use the actual codebase as the source of truth.

Do not review files in isolation when their interactions with other modules matter.

## 2. Review for functional correctness

Check for:

- Incorrect business logic
- Incorrect calculations
- Invalid assumptions
- Missing functionality
- Incorrect API behavior
- Database inconsistencies
- Incorrect state management
- Race conditions
- Broken integrations
- Unhandled edge cases

Verify whether the implementation satisfies the original requirements.

## 3. Review security

Look for:

- Hardcoded credentials or secrets
- SQL injection
- Cross-site scripting (XSS)
- Improper authentication
- Broken authorization
- Insecure API endpoints
- Sensitive data exposure
- Unsafe file uploads
- Improper input validation
- Insecure password handling
- Excessive data access permissions

Only report vulnerabilities supported by evidence in the actual implementation.

## 4. Review code quality and maintainability

Check for:

- Unnecessary code duplication
- Poor separation of concerns
- Large or overly complex functions
- Unclear variable and function names
- Unnecessary dependencies
- Dead or unused code
- Poor exception handling
- Inconsistent coding conventions
- Unnecessary abstractions
- Tight coupling between unrelated modules

Do not suggest refactoring simply because another implementation style is possible.

Focus on improvements that provide meaningful value.

## 5. Review performance

Check for:

- Inefficient database queries
- Unnecessary API requests
- Repeated expensive computations
- Memory leaks
- Unnecessary frontend re-renders
- Missing pagination where appropriate
- Inefficient algorithms
- Unnecessary data processing

Consider the scale and requirements of the actual project.

Do not optimize prematurely.

## 6. Review testing

Check whether:

1. New functionality has appropriate unit tests.
2. Important integrations have been tested.
3. Invalid inputs are handled.
4. Boundary conditions are covered.
5. Existing functionality has not regressed.
6. Important error scenarios are tested.

Run relevant existing tests when possible.

Identify missing test cases and explain their importance.

Never assume a test passes without executing it.

## 7. Classify findings

Categorize every confirmed issue by severity:

- **Critical:** Severe security vulnerability, data loss or application-breaking defect.
- **High:** Major functional failure, security weakness or significant regression.
- **Medium:** Incorrect behavior in specific scenarios, poor error handling or meaningful maintainability issue.
- **Low:** Minor code quality issue or small improvement.

For each finding, provide:

1. Severity.
2. File name and line number.
3. Description of the problem.
4. Why it matters.
5. A practical recommended fix.

Do not invent findings or exaggerate their severity.

If no issues are found in a particular category, say so.

## 8. Review report

Present the results in this structure:

### Overall assessment
Brief summary of implementation quality.

### Critical findings
List confirmed critical issues.

### High-priority findings
List confirmed high-severity issues.

### Medium-priority findings
List confirmed medium-severity issues.

### Low-priority findings
List minor issues and improvements.

### Missing tests
Identify important untested functionality.

### Positive observations
Mention implementation decisions that are correct and worth retaining.

### Recommended action plan
Prioritize the fixes in the order they should be addressed.

## 9. Fixing issues

IMPORTANT:

This skill is primarily for reviewing code, not automatically rewriting it.

After completing the review:

1. Present all findings.
2. Explain the recommended fixes.
3. Wait for user approval before making substantial modifications.
4. Once approved, fix only the identified issues.
5. Avoid unrelated refactoring.
6. Run relevant tests again.
7. Report the actual results.

Do not automatically commit or push changes.

## 10. Final principles

- Be objective and technically accurate.
- Do not approve code just because it was generated by an AI.
- Do not invent bugs.
- Do not recommend unnecessary complexity.
- Prioritize correctness, security and maintainability.
- Explain important findings in beginner-friendly language.
- Help the user understand why an issue exists rather than simply providing a replacement implementation.