//! A procedural planet with cities, villages and one connected, drivable road network.
//!
//! [`Planet`] knows the whole globe; [`World`] is one tile of it in full detail.
//!
//! ```no_run
//! use city_generator::{Planet, PlanetConfig, World};
//! use std::sync::Arc;
//!
//! let config = PlanetConfig { diameter_km: 100.0, ..Default::default() };
//! let planet = Arc::new(Planet::new(config, &|stage| println!("{stage}")));
//! let world = World::generate(&planet, planet.capital);
//! let route = world.roads.route(0, 42);
//! ```

pub mod geom;
pub mod highways;
pub mod lanes;
pub mod lots;
pub mod mesh;
pub mod network;
pub mod noise;
pub mod plan;
pub mod planet;
pub mod rng;
pub mod settlement;
pub mod streets;
pub mod terrain;
pub mod traffic;
pub mod world;

pub use network::RoadNetwork;
pub use planet::{Planet, PlanetConfig};
pub use world::World;
