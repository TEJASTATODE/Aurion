# Changelog

## 0.2.1

- Fixed: a crash just before the write-ahead log was emptied could delete an
  acknowledged vector, if its id had been removed, compacted away and reused
  since the last checkpoint. Log records are now numbered, and recovery skips
  those already saved in segment files.
- Databases made with earlier versions open normally and are upgraded. After
  that, versions before 0.2.1 refuse to open them.

## 0.2.0

- The package is now `aurion` (previously `aura-tej`).

## 0.1.0

- First release.
