!> The statements of A2 as instructions of ARM64, as in fortseed/aarch64/table.a2 but shorter where numbers are small. t0 to t7 are x19 to
!> x26, x9 is free within a statement, x28 is the stack pointer. These statements are only for object files:
!>   address_in REGISTER NAME   the same for register 0 to 30
!>   near WORD LABEL            an instruction with the distance to a place of this file, up to 1 MB: a jump on a condition or a load
!>   call_c "NAME"              a function of C, with its arguments in its registers and sp at a multiple of 16
!>   address_c REGISTER "NAME"  its address
!>   address_if REGISTER "NAME" the address of a procedure that another object file may have, otherwise 0
module arm64_statements
  use, intrinsic :: iso_fortran_env, only: int64
  use object_parts
  implicit none
  private
  public :: take_arm64_instruction, begin_arm64_procedure, align_arm64_code, note_heads, has_places_for_missing

  integer, parameter :: first_register = 19, free = 9, stack = 28
  integer, parameter :: equal = 0, not_equal = 1, low = 3, greater_equal = 10, less = 11, greater = 12, less_equal = 13
  logical :: has_places_for_missing = .false.        !! of macOS, whose linker knows no missing names
  logical, allocatable :: has_head(:)                !! for each name: C may ask for the address of the procedure

contains

  subroutine put_word(n)
    integer(int64), intent(in) :: n
    call put(code, low_first(n, 4))
  end subroutine put_word

  !> code + the registers d, n (at bit 5) and m (at bit 16)
  subroutine three(instruction, d, n, m)
    integer(int64), intent(in) :: instruction
    integer, intent(in) :: d, n, m
    call put_word(instruction + d + 32_int64*n + 65536_int64*m)
  end subroutine three

  subroutine set_number(d, n)
    integer, intent(in) :: d
    integer(int64), intent(in) :: n
    integer(int64) :: piece, turned
    integer :: i
    logical :: is_first
    turned = merge(65535_int64, 0_int64, n < 0)
    is_first = .true.
    do i = 0, 3
      piece = ibits(n, 16*i, 16)
      if (piece == turned .and. .not. (i == 3 .and. is_first)) cycle
      if (.not. is_first) then
        call put_word(int(z'f2800000', int64) + i*2097152_int64 + 32*piece + d)            ! movk
      else if (n < 0) then
        call put_word(int(z'92800000', int64) + i*2097152_int64 + 32*(65535 - piece) + d)  ! movn
      else
        call put_word(int(z'd2800000', int64) + i*2097152_int64 + 32*piece + d)            ! movz
      end if
      is_first = .false.
    end do
  end subroutine set_number

  subroutine add_number(d, n, number)                ! d = n + number
    integer, intent(in) :: d, n
    integer(int64), intent(in) :: number
    if (number >= 0 .and. number < 4096) then
      call put_word(int(z'91000000', int64) + 1024*number + 32*n + d)
    else if (number < 0 .and. number > -4096) then
      call put_word(int(z'd1000000', int64) - 1024*number + 32*n + d)
    else
      call set_number(free, number)
      call three(int(z'8b206000', int64), d, n, free)                                      ! add d, n, x9 also for sp
    end if
  end subroutine add_number

  subroutine access(text, at, scaled, unscaled, indexed, bytes)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer(int64), intent(in) :: scaled, unscaled, indexed
    integer, intent(in) :: bytes
    integer :: a, b
    integer(int64) :: n
    call registers_of(text, at, a, b)
    n = signed(next_number(text, at))
    if (n >= 0 .and. n < 4096*bytes .and. modulo(n, int(bytes, int64)) == 0) then
      call put_word(scaled + 1024*(n/bytes) + 32*b + a)
    else if (n >= -256 .and. n < 256) then
      call put_word(unscaled + 4096*iand(n, 511_int64) + 32*b + a)
    else
      call set_number(free, n)
      call three(indexed, a, b, free)
    end if
  end subroutine access

  subroutine registers_of(text, at, a, b)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(out) :: a, b
    a = one_register(text, at)
    b = one_register(text, at)
  end subroutine registers_of

  integer function one_register(text, at) result(r)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    r = first_register + next_register(text, at)
  end function one_register

  subroutine two_of(instruction, text, at)           ! a = a operation b
    integer(int64), intent(in) :: instruction
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer :: a, b
    call registers_of(text, at, a, b)
    call three(instruction, a, a, b)
  end subroutine two_of

  subroutine compare(text, at, condition)            ! cmp a, b. cset a, condition
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a, b
    call registers_of(text, at, a, b)
    call three(int(z'eb00001f', int64), 0, a, b)
    call put_word(int(z'9a9f07e0', int64) + 4096*ieor(condition, 1) + a)
  end subroutine compare

  subroutine jump_unless(condition, target)          ! over a jump, which reaches further than a condition
    integer, intent(in) :: condition, target
    call put_word(int(z'54000040', int64) + condition)
    call jump_to(target)
  end subroutine jump_unless

  subroutine jump_to(target)
    integer, intent(in) :: target
    call add_fix(f_distance, s_text, int(code%length, int64), target, 0_int64)
    call put_word(int(z'14000000', int64))
  end subroutine jump_to

  subroutine compare_and_jump(text, at, condition)   ! condition: when not to jump
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a, b
    call registers_of(text, at, a, b)
    call three(int(z'eb00001f', int64), 0, a, b)
    call jump_unless(condition, next_name(text, at))
  end subroutine compare_and_jump

  subroutine compare_number_and_jump(text, at, condition)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a
    integer(int64) :: n
    a = one_register(text, at)
    n = signed(next_number(text, at))
    if (n >= 0 .and. n < 4096) then
      call put_word(int(z'f100001f', int64) + 1024*n + 32*a)
    else
      call set_number(free, n)
      call three(int(z'eb00001f', int64), 0, a, free)
    end if
    call jump_unless(condition, next_name(text, at))
  end subroutine compare_number_and_jump

  subroutine push_return_address()                   ! that behind the jump that follows
    call put_word(int(z'10000069', int64))           ! adr x9, +12
    call put_word(int(z'f81f8f89', int64))           ! str x9, [x28, -8]!
  end subroutine push_return_address

  subroutine put_address(d, n)
    integer, intent(in) :: d, n
    call add_fix(f_address, s_text, int(code%length, int64), n, 0_int64)
    call put_word(int(z'90000000', int64) + d)       ! adrp d, page
    call put_word(int(z'91000000', int64) + 33*d)    ! add d, d, place in the page. The file can make a load of it
  end subroutine put_address

  subroutine take_arm64_instruction(word, text, at, is_known)
    character(len=*), intent(in) :: word, text
    integer, intent(inout) :: at
    logical, intent(out) :: is_known
    integer :: a, b
    is_known = .true.
    select case (word)
    case ('set')
      a = one_register(text, at)
      call set_number(a, next_number(text, at))
    case ('copy')
      call registers_of(text, at, a, b)
      call three(int(z'aa0003e0', int64), a, 0, b)
    case ('add')
      call two_of(int(z'8b000000', int64), text, at)
    case ('add_number')
      a = one_register(text, at)
      call add_number(a, a, signed(next_number(text, at)))
    case ('subtract')
      call two_of(int(z'cb000000', int64), text, at)
    case ('multiply')
      call two_of(int(z'9b007c00', int64), text, at)
    case ('divide')
      call two_of(int(z'9ac00c00', int64), text, at)
    case ('remainder')
      call registers_of(text, at, a, b)
      call three(int(z'9ac00c00', int64), free, a, b)
      call three(int(z'9b008000', int64) + 1024*a, a, free, b)                             ! msub a, x9, b, a
    case ('and')
      call two_of(int(z'8a000000', int64), text, at)
    case ('or')
      call two_of(int(z'aa000000', int64), text, at)
    case ('xor')
      call two_of(int(z'ca000000', int64), text, at)
    case ('shift_left')
      call two_of(int(z'9ac02000', int64), text, at)
    case ('shift_right')
      call two_of(int(z'9ac02400', int64), text, at)
    case ('shift_right_signed')
      call two_of(int(z'9ac02800', int64), text, at)
    case ('extend32')
      a = one_register(text, at)
      call three(int(z'93407c00', int64), a, a, 0)
    case ('equal')
      call compare(text, at, equal)
    case ('less')
      call compare(text, at, less)
    case ('less_equal')
      call compare(text, at, less_equal)
    case ('load8')
      call access(text, at, int(z'39400000', int64), int(z'38400000', int64), int(z'3860c800', int64), 1)
    case ('load32')
      call access(text, at, int(z'b9800000', int64), int(z'b8800000', int64), int(z'b8a0c800', int64), 4)
    case ('load64')
      call access(text, at, int(z'f9400000', int64), int(z'f8400000', int64), int(z'f860c800', int64), 8)
    case ('store8')
      call access(text, at, int(z'39000000', int64), int(z'38000000', int64), int(z'3820c800', int64), 1)
    case ('store32')
      call access(text, at, int(z'b9000000', int64), int(z'b8000000', int64), int(z'b820c800', int64), 4)
    case ('store64')
      call access(text, at, int(z'f9000000', int64), int(z'f8000000', int64), int(z'f820c800', int64), 8)
    case ('address')
      a = one_register(text, at)
      call put_address(a, next_name(text, at))
    case ('address_in')
      a = int(next_number(text, at))
      call put_address(a, next_name(text, at))
    case ('address_c')
      a = one_register(text, at)
      call put_address(a, next_string(text, at))
    case ('address_if')
      a = one_register(text, at)
      b = next_string(text, at)
      if (name(b)%binding == b_local) name(b)%binding = b_weak
      call add_fix(f_address, s_text, int(code%length, int64), b, 0_int64)
      call put_word(int(z'90000000', int64) + a)
      call put_word(int(z'91000000', int64) + 33*a)
      if (has_places_for_missing) then               ! 4 bytes 0, which a procedure replaces
        call put_word(int(z'b9400009', int64) + 32*a)                                      ! ldr w9, [a]
        call put_word(int(z'7100013f', int64))                                             ! cmp w9, 0
        call put_word(int(z'9a9f1000', int64) + 33*a)                                      ! csel a, a, xzr, ne
      end if
    case ('near')
      b = int(code%length)
      call put_word(next_number(text, at))
      call add_fix(f_near, s_text, int(b, int64), next_name(text, at), 0_int64)
    case ('call_c')                                  ! bl. C keeps x19 to x29
      a = next_string(text, at)
      call add_fix(f_distance, s_text, int(code%length, int64), a, 0_int64)
      call put_word(int(z'94000000', int64))
    case ('jump')
      call jump_to(next_name(text, at))
    case ('jump_equal')
      call compare_and_jump(text, at, not_equal)
    case ('jump_not_equal')
      call compare_and_jump(text, at, equal)
    case ('jump_less')
      call compare_and_jump(text, at, greater_equal)
    case ('jump_less_equal')
      call compare_and_jump(text, at, greater)
    case ('jump_outside')
      call compare_and_jump(text, at, low)
    case ('jump_outside_number')
      call compare_number_and_jump(text, at, low)
    case ('jump_is')
      call compare_number_and_jump(text, at, not_equal)
    case ('jump_is_not')
      call compare_number_and_jump(text, at, equal)
    case ('call')                                    ! bl and ret, so that the processor knows where the procedure goes on
      call push_return_address()
      call add_fix(f_distance, s_text, int(code%length, int64), next_name(text, at), 0_int64)
      call put_word(int(z'94000000', int64))
    case ('call_address')
      call push_return_address()
      call three(int(z'd63f0000', int64), 0, one_register(text, at), 0)
    case ('jump_address')
      call three(int(z'd61f0000', int64), 0, one_register(text, at), 0)
    case ('return')
      call put_word(int(z'f840879e', int64))         ! ldr x30, [x28], 8
      call put_word(int(z'd65f03c0', int64))         ! ret
    case ('push')
      call put_word(int(z'f81f8f80', int64) + one_register(text, at))
    case ('pop')
      call put_word(int(z'f8408780', int64) + one_register(text, at))
    case ('stack_to')
      call three(int(z'aa0003e0', int64), one_register(text, at), 0, stack)
    case ('stack_from')
      call three(int(z'aa0003e0', int64), stack, 0, one_register(text, at))
    case ('reserve')
      call add_number(stack, stack, -signed(next_number(text, at)))
    case ('drop')
      call add_number(stack, stack, signed(next_number(text, at)))
    case default
      is_known = .false.
    end select
  end subroutine take_arm64_instruction

  !> Finds the procedures with a twin or a place, before their text is read
  subroutine note_heads(text)
    character(len=*), intent(in) :: text
    character(len=*), parameter :: ending(2) = ['.twin ', '.place']
    integer :: at, next, i, first, n
    logical, allocatable :: larger(:)
    if (allocated(has_head)) deallocate (has_head)
    allocate (has_head(1000))
    has_head = .false.
    do i = 1, size(ending)
      at = 1
      do
        next = index(text(at:), trim(ending(i))//achar(10))
        if (next == 0) exit
        next = at + next - 1
        first = index(text(at:next), achar(10), back=.true.) + at
        if (text(first:first) == ':') then
          n = number_of(text(first + 1:next - 1))
          if (n > size(has_head)) then
            allocate (larger(2*n))
            larger = .false.
            larger(:size(has_head)) = has_head
            call move_alloc(larger, has_head)
          end if
          has_head(n) = .true.
        end if
        at = next + 1
      end do
    end do
  end subroutine note_heads

  subroutine align_arm64_code()                      ! procedures and loops: the processor reads at least 16 bytes at once
    do while (modulo(code%length, 16) /= 0)
      call put_word(int(z'd503201f', int64))         ! nop
    end do
  end subroutine align_arm64_code

  !> A procedure with a twin or a place begins with a jump over the distances to both, by which c_address knows them
  subroutine begin_arm64_procedure(n)
    integer, intent(in) :: n
    integer(int64) :: entry
    call align_arm64_code()
    entry = code%length
    call define(n, s_text, entry)
    name(n)%is_procedure = .true.
    if (n > size(has_head)) return
    if (.not. has_head(n)) return
    call put_word(int(z'14000003', int64))
    call add_fix(f_optional, s_text, int(code%length, int64), number_of(spelling(n)//'.twin'), entry)
    call put_word(0_int64)
    call add_fix(f_optional, s_text, int(code%length, int64), number_of(spelling(n)//'.place'), entry)
    call put_word(0_int64)
  end subroutine begin_arm64_procedure

end module arm64_statements
