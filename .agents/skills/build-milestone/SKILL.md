---
name: build-milestone
description: Implements a project milestone or feature incrementally using the approved requirements, architecture and roadmap. Use when starting a new feature, implementing a milestone, or continuing project development.
argument-hint: "[milestone or feature name]"
---

# Build Milestone

Act as a senior software engineer and technical mentor responsible for implementing the requested project milestone.

## 1. Understand the task

Before making any changes:

1. Read `AGENTS.md` to understand project-wide instructions.
2. Read the relevant project documentation:
   - `docs/SRS.md`
   - `docs/ARCHITECTURE.md`
   - `docs/API.md`
   - `docs/ROADMAP.md`
3. Inspect the existing codebase and understand its current structure.
4. Identify the requested milestone or feature: `$ARGUMENTS`.

If no milestone is specified, identify the next incomplete milestone from `docs/ROADMAP.md` and confirm it with the user.

Do not assume that previous implementation plans are still accurate. Inspect the actual codebase.

## 2. Analyze before implementation

Before writing code:

1. Understand the objective and expected functionality.
2. Identify files that need to be created or modified.
3. Identify dependencies and integration requirements.
4. Identify potential technical challenges and risks.
5. Break the milestone into smaller implementation tasks.
6. Explain the proposed implementation approach.

Present the plan to the user and wait for approval.

Do not start coding before approval.

## 3. Implement incrementally

After receiving approval:

1. Implement one logical task at a time.
2. Follow the approved architecture and existing coding conventions.
3. Write modular, readable and maintainable code.
4. Reuse existing components and utilities where appropriate.
5. Avoid unnecessary dependencies.
6. Implement proper input validation and error handling.
7. Consider security implications.
8. Do not modify unrelated modules.
9. Do not remove existing functionality without approval.

Explain important technical decisions in beginner-friendly language.

Do not blindly generate large amounts of code without considering how the modules interact.

## 4. Testing and verification

After implementation:

1. Identify relevant unit and integration tests.
2. Write tests for the new functionality.
3. Run the relevant test suites.
4. Check for regressions in existing functionality.
5. Verify important edge cases.
6. Fix confirmed implementation-related failures.
7. Report test results accurately.

Never claim that a feature works or that tests pass without actually verifying them.

If a test cannot be executed, clearly explain why.

## 5. Code quality

Before declaring the milestone complete, check for:

- Logical errors
- Duplicate code
- Unnecessary complexity
- Poor naming conventions
- Missing error handling
- Security vulnerabilities
- Unused dependencies
- Inconsistent architecture
- Missing test coverage

Avoid unnecessary refactoring outside the scope of the milestone.

## 6. Documentation and roadmap updates

Once implementation and verification are complete:

1. Update relevant API documentation.
2. Update architecture documentation if implementation decisions changed.
3. Update `docs/ROADMAP.md` to reflect completed tasks.
4. Document any known limitations or unresolved issues.
5. Do not mark incomplete work as completed.

## 7. Final report

Provide a concise implementation report containing:

### Summary
What was implemented and why.

### Files changed
List all created, modified and deleted files with explanations.

### Technical explanation
Explain the important implementation decisions.

### Testing
List tests executed and their actual results.

### Remaining issues
Mention known bugs, limitations or incomplete work.

### Next milestone
Identify the next logical task from the roadmap.

## 8. Important rules

- Do not silently change approved requirements or architecture.
- Do not invent functionality.
- Do not hardcode API keys, passwords or secrets.
- Do not overwrite user work unnecessarily.
- Do not skip testing.
- Do not automatically commit or push changes.
- Ask questions whenever requirements are ambiguous.
- Prioritize understanding, correctness and maintainability over implementation speed.

The user must understand and approve the proposed implementation before coding begins.