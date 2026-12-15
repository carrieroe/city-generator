//! Drives one car from the middle of the capital to the next tile, using only the road data.
//! It keeps to speed limits, stops at stop signs and waits at red lights.
//!
//! Run with: cargo run --release --example drive_route

use city_generator::lanes::{RightOfWay, Step};
use city_generator::network::Light;
use city_generator::{Planet, PlanetConfig, RoadNetwork, World};
use std::sync::Arc;

fn main() {
    let config = PlanetConfig { diameter_km: 100.0, ..Default::default() };
    let planet = Arc::new(Planet::new(config, &|_| {}));
    let world = World::generate(&planet, planet.capital);
    let net = &world.roads;
    let city = &world.settlements[0];
    let start = net.nearest_lane(net.nodes[city.center_node].pos).unwrap().0;
    // Cars leave the tile at a gate, and carry on from the same gate of the neighbour.
    let gate = &world.gates[0];
    let last = net.lanes_in(&net.nodes[gate.node].arms[0])[0];
    let route = net.route(start, last).expect("all roads are connected");

    let (mut time, mut distance, mut stops) = (0.0f32, 0.0f32, 0);
    // Seconds per simulation tick.
    let dt = 0.1;
    for (i, step) in route.iter().enumerate() {
        let (points, length, limit) = match *step {
            Step::Drive(lane) => {
                let l = &net.lanes[lane];
                // A lane change happens alongside, so drive the stretch only once.
                if matches!(route.get(i + 1), Some(Step::ChangeLane(_))) {
                    continue;
                }
                (&l.points, l.length, l.speed_limit_kmh)
            }
            Step::ChangeLane(_) => continue,
            Step::Cross(connector) => {
                let c = &net.connectors[connector];
                match c.right_of_way {
                    RightOfWay::Stop => {
                        stops += 1;
                        time += 2.0;
                    }
                    RightOfWay::Signal(_) => {
                        let arrived = time;
                        while net.light(connector, time) != Some(Light::Green) {
                            time += dt;
                        }
                        stops += (time > arrived) as i32;
                    }
                    // With other traffic, wait here until `c.yields_to` is clear.
                    RightOfWay::Yield | RightOfWay::Priority => {}
                }
                (&c.points, c.length, c.speed_limit_kmh)
            }
        };
        let mut s = 0.0;
        while s < length {
            // `pose` gives the position and heading to place a car model at.
            let (_position, _heading) = RoadNetwork::pose(points, s);
            s += limit / 3.6 * dt;
            time += dt;
        }
        distance += length;
    }
    println!(
        "{} -> tile {}: {:.1} km in {:.0} s, stopping {} times over {} steps",
        city.name,
        gate.neighbor,
        distance / 1000.0,
        time,
        stops,
        route.len()
    );
}
