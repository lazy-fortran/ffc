!> Makes the machine code of an object file for x86-64 as short as its jumps allow, and gives loops and procedures a good place.
!> object_writer writes each jump with 4 bytes of distance. Most of them need only one, see the forms of Jcc and JMP in volume 2 of
!> the Software Developer's Manual of Intel. It starts with all jumps short and makes those long that do not reach their label, until
!> all do. A jump that was made long stays long, so this ends.
module code_places
  use, intrinsic :: iso_fortran_env, only: int64
  use object_parts
  implicit none
  private
  public :: open_places, note_loop, note_procedure, note_numbers, settle_code

  integer, parameter :: of_loop = 1, of_procedure = 2, of_numbers = 3, of_jump = 4, of_condition = 5
  type :: event_record                               !! something in the code that changes its length
    integer :: kind, place, fix                      !! place: in the code as it was written
    integer :: bytes                                 !! of the loop, the largest number
    integer :: target                                !! of a jump: the last event in front of its label
    logical :: is_long
  end type event_record
  type(event_record), allocatable :: event(:), gap(:)
  integer :: gaps, events
  integer, allocatable :: change(:)                  ! of the places behind event i

contains

  subroutine open_places()
    gaps = 0
    if (.not. allocated(gap)) allocate (gap(64))
  end subroutine open_places

  subroutine note_loop(bytes)                        ! it begins here
    integer, intent(in) :: bytes
    call note(of_loop, bytes)
  end subroutine note_loop

  subroutine note_procedure()
    call note(of_procedure, 0)
  end subroutine note_procedure

  subroutine note_numbers(bytes)                     ! they begin here, none shall stand on both sides of a page or cache line
    integer, intent(in) :: bytes
    call note(of_numbers, bytes)
  end subroutine note_numbers

  subroutine note(kind, bytes)
    integer, intent(in) :: kind, bytes
    type(event_record), allocatable :: larger(:)
    if (gaps == size(gap)) then
      allocate (larger(2*gaps))
      larger(:gaps) = gap
      call move_alloc(larger, gap)
    end if
    gaps = gaps + 1
    gap(gaps) = event_record(kind, code%length, 0, bytes, 0, .false.)
  end subroutine note

  subroutine settle_code()
    integer :: i, old
    logical :: is_settled
    call find_events()
    do
      call find_places()
      is_settled = .true.
      do i = 1, events
        if (event(i)%kind < of_jump .or. event(i)%is_long) cycle
        old = int(name(fix(event(i)%fix)%name)%place)
        if (abs(old + change(event(i)%target) - event(i)%place - change(i - 1) - 2) <= 127) cycle
        event(i)%is_long = .true.
        is_settled = .false.
      end do
      if (is_settled) exit
    end do
    call write_code()
    do i = 1, count
      if (name(i)%section == s_text) name(i)%place = new_place(name(i)%place)
    end do
  end subroutine settle_code

  !> The jumps to labels of this file, and between them the places for gaps
  subroutine find_events()
    integer :: i, k, place, kind
    if (allocated(event)) deallocate (event, change)
    allocate (event(gaps + fixes), change(0:gaps + fixes))
    events = 0
    k = 1
    do i = 1, fixes
      if (fix(i)%kind /= f_distance) cycle
      if (name(fix(i)%name)%section /= s_text .or. name(fix(i)%name)%binding == b_weak) cycle
      kind = kind_of_jump(int(fix(i)%place))
      if (kind == 0) cycle
      place = int(fix(i)%place) - merge(1, 2, kind == of_jump)
      do while (k <= gaps)
        if (gap(k)%place > place) exit
        events = events + 1
        event(events) = gap(k)
        k = k + 1
      end do
      events = events + 1
      event(events) = event_record(kind, place, i, 0, 0, .false.)
    end do
    event(events + 1:events + gaps - k + 1) = gap(k:gaps)
    events = events + gaps - k + 1
    do i = 1, events
      if (event(i)%kind >= of_jump) event(i)%target = last_event(name(fix(event(i)%fix)%name)%place)
    end do
  end subroutine find_events

  !> What stands in front of a distance. No other instruction with a distance to a label has these bytes there: a place in memory
  !> would be chosen by a byte whose upper two bits are 0
  integer function kind_of_jump(place) result(kind)
    integer, intent(in) :: place
    kind = 0
    if (code%c(place:place) == achar(233)) then
      kind = of_jump
    else if (place > 1) then
      if (code%c(place - 1:place - 1) == achar(15) .and. iachar(code%c(place:place))/16 == 8) kind = of_condition
    end if
  end function kind_of_jump

  pure integer function end_of(e)                    ! in the code as it was written
    type(event_record), intent(in) :: e
    end_of = e%place
    if (e%kind == of_jump) end_of = e%place + 5
    if (e%kind == of_condition) end_of = e%place + 6
  end function end_of

  pure integer function last_event(place) result(i)  ! that ends in front of the place
    integer(int64), intent(in) :: place
    integer :: behind, middle
    i = 0
    behind = events + 1
    do while (behind - i > 1)
      middle = (i + behind)/2
      if (end_of(event(middle)) <= place) then
        i = middle
      else
        behind = middle
      end if
    end do
  end function last_event

  pure integer(int64) function new_place(place)
    integer(int64), intent(in) :: place
    new_place = place + change(last_event(place))
  end function new_place

  subroutine find_places()
    integer :: i
    change(0) = 0
    do i = 1, events
      select case (event(i)%kind)
      case (of_loop)
        change(i) = change(i - 1) + gap_of_loop(event(i)%place + change(i - 1), event(i)%bytes - saved_bytes(i))
      case (of_procedure)
        change(i) = change(i - 1) + modulo(-(event(i)%place + change(i - 1)) - 8, 16)
      case (of_numbers)
        change(i) = change(i - 1) + modulo(-(event(i)%place + change(i - 1)), event(i)%bytes)
      case default
        change(i) = change(i - 1)
        if (.not. event(i)%is_long) change(i) = change(i) - merge(3, 4, event(i)%kind == of_jump)
      end select
    end do
  end subroutine find_places

  pure integer function saved_bytes(loop) result(bytes)        ! by the short jumps of a loop
    integer, intent(in) :: loop
    integer :: i
    bytes = 0
    do i = loop + 1, events
      if (event(i)%place >= event(loop)%place + event(loop)%bytes) exit
      if (event(i)%kind >= of_jump .and. .not. event(i)%is_long) bytes = bytes + merge(3, 4, event(i)%kind == of_jump)
    end do
  end function saved_bytes

  !> A processor keeps decoded instructions by pieces of 64 bytes, those of Intel up to 2020 none of a piece of 32 bytes that a
  !> jump touches the end of. So a short loop stands in as few pieces as possible, its last instructions within one of 32
  pure integer function gap_of_loop(place, bytes) result(skipped)
    integer, intent(in) :: place, bytes
    integer, parameter :: piece = 64, last_bytes = 9 ! a comparison and its jump
    integer :: first, least, k
    least = (bytes + piece - 1)/piece
    skipped = -1
    do k = 0, piece - 1
      first = mod(place + k, piece)
      if ((first + bytes + piece - 1)/piece > least) cycle
      if (skipped < 0) skipped = k                   ! the first one that stands in few pieces
      if ((first + bytes)/32 == (first + bytes - last_bytes)/32) then
        skipped = k
        exit
      end if
    end do
  end function gap_of_loop

  subroutine write_code()
    character(len=:), allocatable :: old
    integer :: i, k, from, length, bytes
    character(len=1) :: condition
    old = code%c(:code%length)
    length = code%length
    call clear(code, length + 64*gaps + 16)
    from = 1                                         ! the first byte that is not copied yet
    k = 1
    do i = 1, events
      call keep_fixes(event(i)%place, change(i - 1))
      call put(code, old(from:event(i)%place))
      from = event(i)%place + 1
      bytes = change(i) - change(i - 1)
      select case (event(i)%kind)
      case (of_loop)
        call put_nothing(bytes)
      case (of_procedure, of_numbers)
        call put(code, repeat(achar(204), bytes))
      case default
        if (event(i)%is_long) cycle
        condition = achar(235)
        if (event(i)%kind == of_condition) condition = achar(iachar(old(from + 1:from + 1)) - 16)
        call put(code, condition//achar(0))
        fix(k)%kind = f_short
        fix(k)%place = code%length - 1
        from = end_of(event(i)) + 1
        k = k + 1
      end select
    end do
    call keep_fixes(length, change(events))
    call put(code, old(from:length))

  contains

    subroutine keep_fixes(last, step)                ! those in front of the place move by the step
      integer, intent(in) :: last, step
      do while (k <= fixes)
        if (fix(k)%kind /= f_word .and. fix(k)%kind /= f_got .and. fix(k)%kind /= f_thread) then
          if (fix(k)%place >= last) return
          fix(k)%place = fix(k)%place + step
          if (fix(k)%kind == f_optional) fix(k)%number = fix(k)%number + step
        end if
        k = k + 1
      end do
    end subroutine keep_fixes
  end subroutine write_code

  subroutine put_nothing(bytes)                      ! as few instructions without effect as possible
    integer, intent(in) :: bytes
    integer :: left
    left = bytes
    do while (left > 0)
      select case (min(left, 9))
      case (1)
        call put_bytes(code, [144])
      case (2)
        call put_bytes(code, [102, 144])
      case (3)
        call put_bytes(code, [15, 31, 0])
      case (4)
        call put_bytes(code, [15, 31, 64, 0])
      case (5)
        call put_bytes(code, [15, 31, 68, 0, 0])
      case (6)
        call put_bytes(code, [102, 15, 31, 68, 0, 0])
      case (7)
        call put_bytes(code, [15, 31, 128, 0, 0, 0, 0])
      case (8)
        call put_bytes(code, [15, 31, 132, 0, 0, 0, 0, 0])
      case default
        call put_bytes(code, [102, 15, 31, 132, 0, 0, 0, 0, 0])
      end select
      left = left - min(left, 9)
    end do
  end subroutine put_nothing

end module code_places
