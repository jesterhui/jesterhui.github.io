# jesterhui.github.io

My personal website, styled after my resume.

- `index.html`: the intro and links
- `_data/publications.yml`: every publication; `selected: true` puts one on the page
- `assets/img/publication_preview/`: table-of-contents images for the publications
- `assets/css/main.css`: all of the styling

To preview locally:

```sh
bundle install
bundle exec jekyll serve
```

Pushing to `master` builds the site and deploys it to the `gh-pages` branch.

The typeface is [Libertinus Serif](https://github.com/alerque/libertinus), subset to Latin
characters and used under the SIL Open Font License (`assets/fonts/OFL.txt`).
