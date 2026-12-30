# Release checklist, v0.4.0

## Approvals, each by a person

- [ ] All three manuscript authors agree to the public release, its author list and the statement of the manuscript title and status
- [ ] Institutions of the authors (Gargi Memorial Institute of Technology; Variable Energy Cyclotron Centre; Homi Bhabha National Institute) confirm that the code may be released under MIT with the present copyright notice
- [ ] Decision on the fitted tables estimated partly from RAVDESS (CC BY-NC-SA 4.0)
- [ ] Decision on the notice for result tables computed on CREMA-D (ODbL 1.0)
- [ ] The conference confirms that a public repository naming the authors is compatible with its review process
- [ ] CREMA-D user form filled in

## Technical, on a clean extraction

- [ ] `make install smoke test lint`
- [ ] `make stats check`
- [ ] No recordings, portraits, landmark files, weights, manuscript files or history bundle in the tree

## Publication

- [ ] First push to a private repository; CI run inspected
- [ ] Visibility changed to public by the owner
- [ ] Tag `v0.4.0` and GitHub release with the release notes
- [ ] `date-released` and `license` added to `CITATION.cff`
- [ ] CI badge added after a passing run; licence badge added after the licence decision
- [ ] Repository link added to the manuscript only after the page is publicly reachable
