# jesterhui.github.io

My personal website, styled after my resume.

- `index.html`: positions, education, awards
- `_data/publications.yml`: publications; `selected: true` puts one on the home page
- `_posts/`: blog posts. Add `math: true` to the front matter if a post uses LaTeX.
- `assets/css/main.css`: all of the styling

To preview locally:

```sh
bundle install
bundle exec jekyll serve
```

Pushing to `master` builds the site and deploys it to the `gh-pages` branch.

The typeface is [Libertinus Serif](https://github.com/alerque/libertinus), subset to Latin
characters and used under the SIL Open Font License (`assets/fonts/OFL.txt`).
