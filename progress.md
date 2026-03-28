Original prompt: Make the layout of the board exactly how the actual tabletop board game is like. Image added for reference. No need for images to be added etc, but on a normal macbook pro it should fit completely in view and have the same layout

- 2026-03-28: Reworking the Dune Imperium web UI into a board-first tabletop layout that matches the physical board geometry.
- 2026-03-28: Current shell was partially migrated before this pass; HTML uses a board/rail split but JS still renders the old grouped list. CSS and board renderer need to be replaced together.
- 2026-03-28: Replaced the grouped-list board renderer with a positioned tabletop board. Board now fits a 1440x900 viewport with hidden setup chrome during play.
- 2026-03-28: Verified in browser that hand selection, board-space clicks, combat deploy overlay, AI auto-advance, and console cleanliness still work after the layout rewrite.
