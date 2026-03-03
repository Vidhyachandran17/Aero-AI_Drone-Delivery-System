import asyncio
from mavsdk import System

async def run():
    # Connect to the drone (PX4 SITL default)
    drone = System()
    await drone.connect(system_address="udp://:14540")

    print("Waiting for drone to connect...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print(f"Drone discovered!")
            break

    print("-- Arming")
    await drone.action.arm()

    print("-- Taking off")
    await drone.action.takeoff()
    await asyncio.sleep(5)

    print("-- Flying to waypoint (0,0,5)")
    await drone.action.goto_location(latitude=47.398039859999997,
                                     longitude=8.5455725400000002,
                                     absolute_altitude=5)
    await asyncio.sleep(10)

    print("-- Landing")
    await drone.action.land()

    print("Mission complete!")

if __name__ == "__main__":
    asyncio.run(run())
