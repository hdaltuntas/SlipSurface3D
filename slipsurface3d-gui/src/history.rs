//! Undo/redo over whole-project snapshots.
//!
//! Callers do not announce edits: any difference from the last recorded project,
//! made by any widget or command, becomes one undo step.

use std::path::PathBuf;

use serde_json::Value;
use slipsurface3d::project_model::Project3D;

const DEPTH: usize = 40;

/// A project together with the file it is saved to.
pub type Snapshot = (Project3D, Option<PathBuf>);

pub struct History {
    current: Snapshot,
    key: Value,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
}

impl History {
    pub fn new(project: &Project3D) -> Self {
        Self {
            current: (project.clone(), None),
            key: project.to_json(),
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }

    /// Record the present state. Returns true if the project changed.
    pub fn record(&mut self, project: &Project3D, path: &Option<PathBuf>) -> bool {
        let key = project.to_json();
        if key == self.key {
            // Saving moves the file association without changing the project.
            self.current.1.clone_from(path);
            return false;
        }
        let previous = std::mem::replace(&mut self.current, (project.clone(), path.clone()));
        self.undo.push(previous);
        if self.undo.len() > DEPTH {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.key = key;
        true
    }

    pub fn undo(&mut self) -> Option<Snapshot> {
        let previous = self.undo.pop()?;
        self.redo
            .push(std::mem::replace(&mut self.current, previous));
        self.key = self.current.0.to_json();
        Some(self.current.clone())
    }

    pub fn redo(&mut self) -> Option<Snapshot> {
        let next = self.redo.pop()?;
        self.undo.push(std::mem::replace(&mut self.current, next));
        self.key = self.current.0.to_json();
        Some(self.current.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_change_is_one_step_that_restores_its_own_file() {
        let mut project = Project3D::empty();
        let mut history = History::new(&project);
        let a = Some(PathBuf::from("a.slp3d.json"));
        assert!(!history.record(&project, &a));

        // A direct edit, then a brand new project that is not saved anywhere.
        project.materials[0].c = 42.0;
        assert!(history.record(&project, &a));
        project = Project3D::empty();
        project.summary.title = "Other".into();
        assert!(history.record(&project, &None));

        let (edited, path) = history.undo().unwrap();
        assert_eq!((edited.materials[0].c, path), (42.0, a.clone()));
        let (original, path) = history.undo().unwrap();
        assert_eq!((original.materials[0].c, path), (10.0, a));
        assert!(history.undo().is_none());
        history.redo().unwrap();
        let (other, path) = history.redo().unwrap();
        assert_eq!((other.summary.title.as_str(), path), ("Other", None));
    }
}
