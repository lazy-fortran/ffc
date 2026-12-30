! A loop with more numbers than registers. With FMA, one operand of x*y + z then comes from memory and another one from the stack.
! The rotation of v keeps its length, and x moves by dt*v
program fused_from_memory
  implicit none
  integer, parameter :: dp = kind(1.0d0), n = 9
  real(dp) :: x(n, 3), v(n, 3), old_x(n, 3), old_v(n, 3)
  integer :: i
  do i = 1, n
    x(i, :) = [0.1_dp*cos(1.0_dp*i), 0.1_dp*sin(1.0_dp*i), 0.01_dp*i]
    v(i, :) = [0.3_dp*sin(2.0_dp*i), 0.3_dp*cos(2.0_dp*i), 0.1_dp + 0.01_dp*i]
  end do
  old_x = x
  old_v = v
  call push(x, v, 0.02_dp)
  if (any(abs(x - old_x - 0.02_dp*v) > 1e-15_dp)) stop 1
  if (any(abs(sum(v**2, 2) - sum(old_v**2, 2)) > 1e-15_dp)) stop 2
  if (all(v == old_v)) stop 3
  print '(a)', 'fused operations are right'
contains
  subroutine push(x, v, dt)
    real(dp), intent(inout), contiguous :: x(:, :), v(:, :)
    real(dp), intent(in) :: dt
    real(dp) :: bx, by, bz, tx, ty, tz, s, ux, uy, uz
    integer :: i
    do i = 1, size(x, 1)
      bx = -0.1_dp*x(i, 1)*x(i, 3)
      by = -0.1_dp*x(i, 2)*x(i, 3)
      bz = 1.0_dp + 0.1_dp*x(i, 3)**2
      tx = 0.5_dp*dt*bx
      ty = 0.5_dp*dt*by
      tz = 0.5_dp*dt*bz
      s = 2.0_dp/(1.0_dp + tx*tx + ty*ty + tz*tz)
      ux = v(i, 1) + v(i, 2)*tz - v(i, 3)*ty
      uy = v(i, 2) + v(i, 3)*tx - v(i, 1)*tz
      uz = v(i, 3) + v(i, 1)*ty - v(i, 2)*tx
      v(i, 1) = v(i, 1) + s*(uy*tz - uz*ty)
      v(i, 2) = v(i, 2) + s*(uz*tx - ux*tz)
      v(i, 3) = v(i, 3) + s*(ux*ty - uy*tx)
      x(i, 1) = x(i, 1) + dt*v(i, 1)
      x(i, 2) = x(i, 2) + dt*v(i, 2)
      x(i, 3) = x(i, 3) + dt*v(i, 3)
    end do
  end subroutine push
end program fused_from_memory
